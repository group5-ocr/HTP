# services/detector/detector_service.py
from __future__ import annotations
import os, time
from typing import Any, Optional

# ---- CPU 고정(안전) ----
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")  # 필요시 조정
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from pathlib import Path
import yaml

from services.detector.backends import init_backend  # ← 어댑터 진입점

app = FastAPI(title="HTP YOLO Detector (CPU)")

CFG_PATH = Path("configs/detector.yaml")

def load_cfg() -> dict[str, Any]:
    if not CFG_PATH.exists():
        raise FileNotFoundError(f"Config not found: {CFG_PATH}")
    with CFG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

CFG = load_cfg()

MODEL_PATH = CFG["model_path"]
BACKEND = init_backend(CFG.get("backend", "ultralytics"), MODEL_PATH, CFG.get("nms", {}).get("iou_thresh", 0.6))

SCENE_TYPE = CFG.get("scene_type", "HTP_separate")
SCORE_THRESH: dict[str, float] = CFG.get("score_thresh", {})
NMS: dict[str, float] = CFG.get("nms", {"iou_thresh": 0.6})
CLASS_MAP: dict[str, int] = CFG.get("class_map", {})
LABEL_NORM: dict[str, str] = CFG.get("label_normalize", {})

ANCHORS = {"house", "tree", "person", "남자", "여자", "사람"}

# ---- Torch / OpenCV 스레드 (CPU 최적화) ----
try:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
except Exception:
    pass
try:
    cv2.setNumThreads(int(os.environ.get("OMP_NUM_THREADS", "4")))
except Exception:
    pass

# ---- 유틸 ----
def norm_label(lbl: str) -> str:
    # 표준 라벨로 매핑
    return LABEL_NORM.get(lbl, lbl)

def xyxy_to_norm(box: np.ndarray, W: int, H: int) -> dict[str, float]:
    x1, y1, x2, y2 = box.tolist()
    cx = ((x1 + x2) / 2.0) / W
    cy = ((y1 + y2) / 2.0) / H
    bw = (x2 - x1) / W
    bh = (y2 - y1) / H
    return {"cx": float(cx), "cy": float(cy), "w": float(bw), "h": float(bh)}

def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    # a,b: [x1,y1,x2,y2]
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(0.0, (a[2]-a[0])) * max(0.0, (a[3]-a[1]))
    areaB = max(0.0, (b[2]-b[0])) * max(0.0, (b[3]-b[1]))
    union = areaA + areaB - inter + 1e-9
    return float(inter / union)

def contains(parent_norm: dict[str, float], child_norm: dict[str, float]) -> bool:
    # child center가 parent 박스 내부인지 간단 체크
    px, py, pw, ph = parent_norm["cx"], parent_norm["cy"], parent_norm["w"], parent_norm["h"]
    cx, cy = child_norm["cx"], child_norm["cy"]
    return (abs(cx - px) <= pw / 2.0) and (abs(cy - py) <= ph / 2.0)

def pick_parent_for_child(child_box: np.ndarray, parents: list[dict[str, Any]]) -> Optional[int]:
    # IoU 최댓값 상위 객체 id 반환. 동률/없음이면 None.
    if not parents:
        return None
    best_iou = -1.0
    best_id: Optional[int] = None
    for p in parents:
        iou = iou_xyxy(child_box, p["xyxy"])
        if iou > best_iou:
            best_iou, best_id = iou, p["id"]
    if best_iou < 0.05:
        return None
    return best_id

def build_response(objs: list[dict[str, Any]], childs: list[dict[str, Any]], W: int, H: int, dt: float, page_role: str) -> dict[str, Any]:
    # 학습 가중치 파일명에서 버전 추정 (권장: 커밋 해시/태그 포함)
    model_version = Path(MODEL_PATH).name

    # 상위/하위 출력 가공
    objects_out = [{
        "id": o["id"],
        "label": o["label"],
        "class_id": CLASS_MAP.get(o["label"], -1),
        "score": float(o["score"]),
        "bbox_norm": xyxy_to_norm(o["xyxy"], W, H)
    } for o in objs]

    children_out = [{
        "id": c["id"],
        "parent_id": c.get("parent_id"),
        "label": c["label"],
        "class_id": CLASS_MAP.get(c["label"], -1),
        "score": float(c["score"]),
        "bbox_norm": xyxy_to_norm(c["xyxy"], W, H)
    } for c in childs]

    return {
        "schema": "llm-ready-detect@v1",
        "scene_type": SCENE_TYPE,
        "page_role": page_role,
        "meta": {
            "width": W, "height": H,
            "class_map": CLASS_MAP,
            "score_thresh": SCORE_THRESH,
            "nms": {"iou_thresh": NMS.get("iou_thresh", 0.6)},
            "model_version": model_version,
            "latency_s": round(dt, 3),
            "schema_version": "1.0.0",
            "flags": []
        },
        "objects": objects_out,
        "children": children_out
    }

# ---- 엔드포인트 ----
@app.get("/health")
def health():
    return {"ok": True, "model": Path(MODEL_PATH).name, "device": "cpu"}

@app.post("/detect")
async def detect(image: UploadFile, page_role: str = Form(...)):
    raw = await image.read()
    buf = np.frombuffer(raw, np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is None:
        return JSONResponse({"error": "invalid image"}, status_code=400)
    H, W = im.shape[:2]
    t0 = time.time()

    # 1) 백엔드 추론 (어댑터)
    dets = BACKEND.predict(im)  # [{"label": str, "score": float, "xyxy": np.ndarray[4]}, ...]

    # 2) 상/하위 분리 + 표준 라벨 매핑
    objs: list[dict[str, Any]] = []
    childs: list[dict[str, Any]] = []
    parents_pool: list[dict[str, Any]] = []
    _id = 100

    for d in dets:
        raw_label = d["label"]
        label = norm_label(raw_label)
        score = float(d["score"])
        xyxy = np.asarray(d["xyxy"], dtype=float)

        rec = {"id": _id, "label": label, "score": score, "xyxy": xyxy}
        if (label in {"house", "tree", "person"}) or (raw_label in ANCHORS):
            objs.append(rec)
            parents_pool.append(rec)
        else:
            child = {"id": _id, "label": label, "score": score, "xyxy": xyxy, "parent_id": None}
            childs.append(child)
        _id += 1

    # 3) parent_id 매핑 (IoU 최대 → 폴백: center 포함)
    for ch in childs:
        pid = pick_parent_for_child(ch["xyxy"], parents_pool)
        if pid is None:
            ch_norm = xyxy_to_norm(ch["xyxy"], W, H)
            for p in parents_pool:
                if contains(xyxy_to_norm(p["xyxy"], W, H), ch_norm):
                    pid = p["id"]; break
        ch["parent_id"] = pid

    # 4) 응답 구성
    dt = time.time() - t0
    return build_response(objs, childs, W, H, dt, page_role)
