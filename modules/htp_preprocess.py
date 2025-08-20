from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

# HTP(집/나무/사람) 전처리 코드
# 존재/개수/크기비/버킷팅 + 신뢰도/플래그

# 이거는 하면서 조절하기 -> 모델 성능에 맞춰서 조절해야 할듯
DEFAULT_CHILD_THRESH = 0.50
ANCHOR_SCORE_WEAK = 0.60


# ---- 라벨 정규화 (한글/영문 혼재 대비) ----
LABEL_NORMALIZE = {
    # 상위
    "house": "house", "집": "house", "집전체": "house",
    "tree": "tree", "나무": "tree", "나무전체": "tree",
    "person": "person", "사람": "person", "사람전체": "person",
    "남자": "person", "여자": "person", "man": "person", "woman": "person",
    "boy": "person", "girl": "person",

    # 집 하위
    "door": "door", "문": "door",
    "window": "window", "창문": "window",
    "chimney": "chimney", "굴뚝": "chimney",
    "smoke": "smoke", "연기": "smoke",
    "fence": "fence", "울타리": "fence",

    # 나무 하위
    "root": "root", "뿌리": "root",
    "crown": "crown", "수관": "crown",
    "branch": "branch", "가지": "branch",
    "flower": "flower", "꽃": "flower",
    "fruit": "fruit", "열매": "fruit",
    "bird": "bird", "새": "bird",
    "squirrel": "squirrel", "다람쥐": "squirrel",
    "swing": "swing", "그네": "swing",

    # 사람 하위
    "head": "head", "머리": "head",
    "face": "face", "얼굴": "face",
    "hand": "hand", "손": "hand",
    "arm": "arm", "팔": "arm",
    "shoe": "shoe", "신발": "shoe",
    "sneaker": "sneaker", "운동화": "sneaker",
    "women_shoe": "women_shoe", "여자구두": "women_shoe",
    "men_shoe": "men_shoe", "남자구두": "men_shoe",
    "button": "button", "단추": "button",
    "pocket": "pocket", "주머니": "pocket",
}

ANCHOR_SET = {"house", "tree", "person"}

# ---- 유틸 ----
def norm_label(x: str) -> str:
    return LABEL_NORMALIZE.get(x, x)

def get_thresh(meta: Dict[str, Any], raw_label: str, default: float = DEFAULT_CHILD_THRESH) -> float:
    """meta.score_thresh에 있으면 사용, 없으면 default. (원라벨/정규라벨 모두 조회)"""
    st = (meta or {}).get("score_thresh") or {}
    nl = norm_label(raw_label)
    return float(st.get(raw_label) or st.get(nl) or default)

def area_ratio(child_bbox: Dict[str, float], parent_bbox: Dict[str, float]) -> float:
    cw, ch = child_bbox.get("w", 0.0), child_bbox.get("h", 0.0)
    pw, ph = parent_bbox.get("w", 0.0), parent_bbox.get("h", 0.0)
    denom = (pw * ph) if (pw > 0 and ph > 0) else 1e-9
    return (cw * ch) / denom

def bucket_size_ratio(x: float, cuts: Tuple[float, float] = (0.03, 0.08)) -> str:
    a, b = cuts
    if x < a: return "small"
    if x < b: return "medium"
    return "large"

def to_grid3x3(cx: float, cy: float) -> int:
    """원하면 LLM에 추가로 제공 가능(이번 스펙엔 필수 아님). 1..9"""
    col = 0 if cx < 1/3 else (1 if cx < 2/3 else 2)
    row = 0 if cy < 1/3 else (1 if cy < 2/3 else 2)
    return row*3 + col + 1

# ---- 메인 전처리 ----
def preprocess_htp(doc: Dict[str, Any], selected_type: Optional[str] = None) -> Dict[str, Any]:
    """
    입력: YOLO 구조화 JSON(문서 전체)
    출력: LLM 요약 스키마 (selected_type 블록만 채워도 OK)
    - selected_type: "house"|"tree"|"person" (사용자 선택 우선), None이면 score 최고 앵커 자동 선택
    """
    meta = doc.get("meta", {})
    objects = doc.get("objects", [])
    children = doc.get("children", [])

    # 1) 라벨 정규화
    for o in objects:
        o["label"] = norm_label(o.get("label", ""))
    for c in children:
        c["label"] = norm_label(c.get("label", ""))

    # 2) 앵커 선택 (사용자 지정 > 자동 최고점)
    anchor_type = None
    anchor_obj = None

    if selected_type:
        st = norm_label(selected_type)
        anchor_type = st if st in ANCHOR_SET else None

    anchors = [o for o in objects if o.get("label") in ANCHOR_SET]
    anchors_sorted = sorted(anchors, key=lambda x: x.get("score", 0.0), reverse=True)

    if anchor_type:
        anchor_obj = next((o for o in anchors_sorted if o["label"] == anchor_type), None)
        if anchor_obj is None and anchors_sorted:
            # 해당 타입이 없으면 최고점으로 fallback
            anchor_obj = anchors_sorted[0]
            anchor_type = anchor_obj["label"]
    else:
        if anchors_sorted:
            anchor_obj = anchors_sorted[0]
            anchor_type = anchor_obj["label"]

    # 3) 앵커/자식 준비
    anchor_score = float(anchor_obj.get("score", 0.0)) if anchor_obj else 0.0
    anchor_bbox = (anchor_obj or {}).get("bbox_norm") or {}
    anchor_id = (anchor_obj or {}).get("id")

    kids = [c for c in children if anchor_id and c.get("parent_id") == anchor_id]

    # 4) 공통 헬퍼
    def present_any(names: List[str]) -> bool:
        s = 0
        for c in kids:
            lab = c["label"]
            if lab in names and c.get("score", 0.0) >= get_thresh(meta, lab):
                s += 1
                break
        return s > 0

    def count_label(name: str) -> int:
        th = get_thresh(meta, name)
        return sum(1 for c in kids if c["label"] == name and c.get("score", 0.0) >= th)

    def max_size(name: str) -> float:
        th = get_thresh(meta, name)
        vals = []
        for c in kids:
            if c["label"] == name and c.get("score", 0.0) >= th:
                vals.append(area_ratio(c.get("bbox_norm", {}), anchor_bbox))
        return max(vals) if vals else 0.0

    # 5) 타입별 특성 계산
    house_features, tree_features, person_features = {}, {}, {}

    if anchor_type == "house":
        door_cnt = count_label("door")
        door_max_ratio = max_size("door")
        window_cnt = count_label("window")
        house_features = {
            "door_count": door_cnt,
            "door_size_ratio_max": round(door_max_ratio, 5),
            "door_size_bucket": bucket_size_ratio(door_max_ratio),
            "window_count": window_cnt,
            "window_count_bucket": ("0" if window_cnt == 0 else ("1-2" if window_cnt <= 2 else ">=3")),
            "chimney_or_smoke_present": present_any(["chimney", "smoke"]),
            "fence_present": present_any(["fence"]),
        }

    elif anchor_type == "tree":
        branch_cnt = count_label("branch")
        flora_fauna_total = sum([
            count_label("flower"),
            count_label("fruit"),
            count_label("bird"),
            count_label("squirrel")
        ])
        tree_features = {
            "root_present": present_any(["root"]),
            "crown_or_branch_present": present_any(["crown", "branch"]),
            "branch_count": branch_cnt,
            "branch_count_bucket": ("0-2" if branch_cnt <= 2 else ("3-6" if branch_cnt <= 6 else ">=7")),
            "flora_fauna_total_count": flora_fauna_total,
            "flora_fauna_bucket": ("0" if flora_fauna_total == 0 else ("1-2" if flora_fauna_total <= 2 else ">=3")),
            "swing_present": present_any(["swing"]),
        }

    elif anchor_type == "person":
        shoes_present = present_any(["sneaker", "women_shoe", "men_shoe", "shoe"])
        person_features = {
            "head_or_face_present": present_any(["head", "face"]),
            "hand_or_arm_present": present_any(["hand", "arm"]),
            "shoes_present": shoes_present,
            "buttons_or_pockets_present": present_any(["button", "pocket"]),
        }

    # 6) 신뢰도/플래그
    flags = list(meta.get("flags", []))
    conf = "medium"
    if not anchor_obj:
        flags.append("no_anchor")
        conf = "low"
    elif anchor_score < ANCHOR_SCORE_WEAK:
        flags.append("low_anchor_score")
        conf = "low"

    if anchor_type == "house" and not any(house_features.values()):
        flags.append("few_children")
        conf = "low"
    if anchor_type == "tree" and not any(tree_features.values()):
        flags.append("few_children")
        conf = "low"
    if anchor_type == "person" and not any(person_features.values()):
        flags.append("few_children")
        conf = "low"

    # (선택) 3x3 위치 정보 제공을 원하면 아래 주석 해제
    grid = {}
    for obj in objects + children:
        b = (obj.get("bbox_norm") or {})
        if {"cx","cy"} <= b.keys():
            grid[str(obj.get("id"))] = to_grid3x3(float(b["cx"]), float(b["cy"]))

    out: Dict[str, Any] = {
        "selected_type": anchor_type or "none",
        "house_features": house_features if anchor_type == "house" else {},
        "tree_features": tree_features if anchor_type == "tree" else {},
        "person_features": person_features if anchor_type == "person" else {},
        "meta": {
            "anchor_score": anchor_score,
            "flags": flags,
            "confidence": conf,
            "grid3x3": grid,  
        }
    }
    return out


# ---- 사용 예시 ----
if __name__ == "__main__":
    import json
    sample = {
        "meta": {
            "score_thresh": {"house":0.45,"tree":0.5,"person":0.45,"window":0.60,"door":0.60}
        },
        "objects": [
            {"id":101,"label":"house","score":0.83,"bbox_norm":{"cx":0.31,"cy":0.48,"w":0.42,"h":0.38}}
        ],
        "children": [
            {"id":201,"parent_id":101,"label":"window","score":0.87,"bbox_norm":{"cx":0.27,"cy":0.46,"w":0.06,"h":0.05}},
            {"id":202,"parent_id":101,"label":"door","score":0.72,"bbox_norm":{"cx":0.30,"cy":0.63,"w":0.08,"h":0.10}}
        ]
    }
    print(json.dumps(preprocess_htp(sample), ensure_ascii=False, indent=2))