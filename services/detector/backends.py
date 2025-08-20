# CPU 전용 추상화: 어떤 백엔드든 predict(im: np.ndarray) -> list[dict]
from __future__ import annotations
from typing import Any
import numpy as np

class BaseDetector:
    def predict(self, im: np.ndarray) -> list[dict[str, Any]]:
        raise NotImplementedError

class UltralyticsBackend(BaseDetector):
    def __init__(self, model_path: str, iou: float):
        from ultralytics import YOLO
        self.model = YOLO(model_path); self.iou = iou
    def predict(self, im: np.ndarray) -> list[dict[str, Any]]:
        r = self.model.predict(source=im, conf=0.1, iou=self.iou, device="cpu", half=False, verbose=False)[0]
        dets = []
        xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
        cls  = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
        conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else []
        names = r.names
        for i in range(len(xyxy)):
            dets.append({"label": names[int(cls[i])], "score": float(conf[i]), "xyxy": xyxy[i]})
        return dets

class CustomYOLOBackend(BaseDetector):
    def __init__(self, model_path: str, iou: float):
        import torch
        # 예: torch.load로 가중치 로딩, self.model.eval()
        self.model = torch.jit.load(model_path) if model_path.endswith(".ptj") else torch.load(model_path, map_location="cpu")
        self.model.eval(); self.iou = iou

    def predict(self, im: np.ndarray) -> list[dict[str, Any]]:
        import torch
        # 여기는 팀 모델의 전처리/후처리 규약에 맞게 구현
        # (예) letterbox → tensor[N,3,H,W] → model → [N, num, 6(xyxy+score+cls)] → torchvision.ops.nms
        t = torch.from_numpy(im[..., ::-1]).permute(2,0,1).float().unsqueeze(0)  # BGR→RGB 여부는 모델에 맞추기
        t /= 255.0
        with torch.no_grad():
            raw = self.model(t)  # 팀 모델의 출력 규격에 맞춰 파싱
        # TODO: raw → dets 파싱 (xyxy/score/label_idx)
        dets = []
        # dets.append({"label": label_name, "score": float(score), "xyxy": np.array([x1,y1,x2,y2])})
        return dets

# 모델과 가중치를 받기 전 테스트를 위함 (기본 yolo 모델은 라벨 감지 못하니까)
class FakeBackend(BaseDetector):
    def predict(self, im: np.ndarray) -> list[dict[str, Any]]:
        H, W = im.shape[:2]
        return [
            # 상위 앵커(집)
            {"label": "house", "score": 0.95, "xyxy": np.array([0.2*W, 0.25*H, 0.75*W, 0.8*H])},
            # 하위(문/창문 2개)
            {"label": "door", "score": 0.9, "xyxy": np.array([0.45*W, 0.6*H, 0.55*W, 0.8*H])},
            {"label": "window", "score": 0.88, "xyxy": np.array([0.30*W, 0.42*H, 0.36*W, 0.48*H])},
            {"label": "window", "score": 0.86, "xyxy": np.array([0.60*W, 0.44*H, 0.66*W, 0.50*H])},
            # (옵션) 울타리, 굴뚝 등 추가 가능
        ]


def init_backend(kind: str, model_path: str, iou: float) -> BaseDetector:
    return UltralyticsBackend(model_path, iou) if kind == "ultralytics" else CustomYOLOBackend(model_path, iou)
