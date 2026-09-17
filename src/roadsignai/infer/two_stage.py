from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms

from roadsignai.infer.overlay import OverlayDet, draw_detections
from roadsignai.infer.tracking import TrackSmoother
from roadsignai.taxonomy import load_taxonomy
from roadsignai.training.classify import build_model


class TwoStageClassifier:
    def __init__(self, weights: Path, device: str | int = 0) -> None:
        self.taxonomy = load_taxonomy()
        self.device = torch.device("cuda" if torch.cuda.is_available() and str(device) != "cpu" else "cpu")
        self.model = build_model(self.taxonomy.n_classes, pretrained=False)
        ckpt = torch.load(weights, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def predict_crop(self, bgr: np.ndarray) -> tuple[int, float]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = self.tf(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            prob = torch.softmax(logits, dim=1)[0]
            conf, idx = prob.max(0)
        return int(idx.item()), float(conf.item())


def crop_with_pad(frame: np.ndarray, xyxy, pad: float = 0.15) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, x1 - bw * pad))
    y1 = int(max(0, y1 - bh * pad))
    x2 = int(min(w, x2 + bw * pad))
    y2 = int(min(h, y2 + bh * pad))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return frame
    return crop
