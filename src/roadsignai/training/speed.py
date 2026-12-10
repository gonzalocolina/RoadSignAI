"""Train the speed-limit reader (R-301 number classifier) on real + synthetic crops."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from roadsignai import REPO_ROOT
from roadsignai.data.speed_crops import (
    CROP_DIR,
    SyntheticSpeedSigns,
    degrade,
    extract_real_crops,
    jitter_crop,
    load_real_crops,
    random_sign_px,
    shrink,
    speed_keys,
    stroke_weight,
    transplant_number,
)
from roadsignai.io import dump_json, load_yaml, repo_relative
from roadsignai.training.classify import _device, build_model

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(crop_bgr: np.ndarray, imgsz: int) -> torch.Tensor:
    # Shrinking: INTER_AREA. Enlarging a small far-away crop: INTER_LINEAR, because
    # INTER_AREA upscales like nearest-neighbour and turns the digits into blocks.
    interp = cv2.INTER_AREA if max(crop_bgr.shape[:2]) >= imgsz else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (imgsz, imgsz), interpolation=interp), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())


class TrainCrops(Dataset):
    """Each item picks a class uniformly, then a real sign with that number painted in
    (p_transplant), a real crop of the class (p_real) or a fresh synthetic one."""

    def __init__(
        self,
        real,
        synth: SyntheticSpeedSigns,
        n_items: int,
        imgsz: int,
        p_real: float,
        p_small: float = 0.6,
        p_transplant: float = 0.0,
    ) -> None:
        self.by_class: dict[int, list] = {}
        self.all_real = [(image, box) for image, box, _ in real]
        for image, box, idx in real:
            self.by_class.setdefault(idx, []).append((image, box))
        self.synth = synth
        self.n_items = n_items
        self.imgsz = imgsz
        self.p_real = p_real
        self.p_small = p_small
        self.p_transplant = p_transplant
        self.n_classes = len(synth.keys)

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, i: int):
        rng = np.random.default_rng()
        idx = int(rng.integers(self.n_classes))
        pool = self.by_class.get(idx, [])
        # Rare real classes (one R-301 90 box) would be shown hundreds of times; cap their share.
        p_real = self.p_real * min(1.0, len(pool) / 20)
        u = rng.random()
        image = None
        real = False
        if self.all_real and u < self.p_transplant:
            # A real sign of any number with this class's catalogue number painted in.
            image, box = self.all_real[int(rng.integers(len(self.all_real)))]
            image = transplant_number(image, box, stroke_weight(self.synth.renders[idx], rng), rng)
            real = image is not None
        elif pool and u < self.p_transplant + p_real:
            image, box = pool[int(rng.integers(len(pool)))]
            real = True
        if image is None:
            image, box = self.synth.sample(idx, rng)
        small = rng.random() < self.p_small
        if small:
            image, box = shrink(image, box, random_sign_px(rng))
        crop = jitter_crop(image, box, rng, train=True)
        if small or not real or rng.random() < 0.5:
            crop = degrade(crop, rng)
        return to_tensor(crop, self.imgsz), idx


# Validation also shrinks every real crop to these sign heights: far signs are where
# the reader fails, and native-size crops alone would not show it.
EVAL_SIGN_PX = (None, 10, 13, 16, 20)


class EvalCrops(Dataset):
    def __init__(self, real, imgsz: int, sign_px: tuple = EVAL_SIGN_PX) -> None:
        self.items = [(image, box, idx, px) for image, box, idx in real for px in sign_px]
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        image, box, idx, px = self.items[i]
        if px is not None:
            image, box = shrink(image, box, px)
        return to_tensor(jitter_crop(image, box, np.random.default_rng(0), train=False), self.imgsz), idx


def balanced_accuracy(pred: np.ndarray, true: np.ndarray) -> float:
    accs = [float((pred[true == c] == c).mean()) for c in np.unique(true)]
    return float(np.mean(accs)) if accs else 0.0


def train_speed_reader(exp_path: Path) -> Path:
    cfg = load_yaml(exp_path)
    torch.manual_seed(int(cfg.get("seed", 42)))
    keys = speed_keys()
    if cfg.get("rebuild_crops", True) or not (CROP_DIR / "train").exists():
        print("[speed] crops:", extract_real_crops())
    real_train = load_real_crops("train", keys)
    real_val = load_real_crops("val", keys)
    imgsz = int(cfg["imgsz"])
    synth = SyntheticSpeedSigns(keys)
    train_ds = TrainCrops(
        real_train,
        synth,
        int(cfg["items_per_epoch"]),
        imgsz,
        float(cfg["p_real"]),
        float(cfg.get("p_small", 0.6)),
        float(cfg.get("p_transplant", 0.0)),
    )
    val_ds = EvalCrops(real_val, imgsz)
    workers = int(cfg.get("workers", 4))
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch"]), shuffle=False, num_workers=workers,
                              persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    device = _device(cfg.get("device", 0))
    model = build_model(len(keys)).to(device)
    epochs = int(cfg["epochs"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=float(cfg["lr"]), total_steps=epochs * len(train_loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    out_dir = REPO_ROOT / cfg.get("project", "runs/speed") / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best = -1.0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = n = 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            sched.step()
            loss_sum += loss.item() * len(labels)
            n += len(labels)
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                preds.append(model(images.to(device)).argmax(1).cpu().numpy())
                trues.append(labels.numpy())
        pred, true = np.concatenate(preds), np.concatenate(trues)
        bal = balanced_accuracy(pred, true)
        print(f"[speed] epoch {epoch} loss={loss_sum / max(n, 1):.4f} val_acc={(pred == true).mean():.4f} val_bal={bal:.4f}")
        if bal >= best:
            best = bal
            torch.save({"state_dict": model.state_dict(), "keys": keys, "imgsz": imgsz, "val_bal_acc": bal, "epoch": epoch}, best_path)
    dump_json(
        REPO_ROOT / "outputs" / "metrics" / f"{cfg['name']}_train.json",
        {"experiment": cfg["name"], "best": repo_relative(best_path), "val_balanced_acc": best,
         "n_real_train": len(real_train), "n_real_val": len(real_val), "minutes": (time.time() - t0) / 60},
    )
    return best_path
