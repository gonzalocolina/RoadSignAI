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
    speed_keys,
)
from roadsignai.io import dump_json, load_yaml, repo_relative
from roadsignai.training.classify import _device, build_model

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(crop_bgr: np.ndarray, imgsz: int) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (imgsz, imgsz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())


class TrainCrops(Dataset):
    """Each item picks a class uniformly, then a real crop (p_real) or a fresh synthetic one."""

    def __init__(self, real, synth: SyntheticSpeedSigns, n_items: int, imgsz: int, p_real: float) -> None:
        self.by_class: dict[int, list] = {}
        for image, box, idx in real:
            self.by_class.setdefault(idx, []).append((image, box))
        self.synth = synth
        self.n_items = n_items
        self.imgsz = imgsz
        self.p_real = p_real
        self.n_classes = len(synth.keys)

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, i: int):
        rng = np.random.default_rng()
        idx = int(rng.integers(self.n_classes))
        pool = self.by_class.get(idx, [])
        # Rare real classes (one R-301 90 box) would be shown hundreds of times; cap their share.
        p_real = self.p_real * min(1.0, len(pool) / 20)
        if pool and rng.random() < p_real:
            image, box = pool[int(rng.integers(len(pool)))]
            crop = jitter_crop(image, box, rng, train=True)
            if rng.random() < 0.5:
                crop = degrade(crop, rng)
        else:
            image, box = self.synth.sample(idx, rng)
            crop = degrade(jitter_crop(image, box, rng, train=True), rng)
        return to_tensor(crop, self.imgsz), idx


class EvalCrops(Dataset):
    def __init__(self, real, imgsz: int) -> None:
        self.items = real
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        image, box, idx = self.items[i]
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
    train_ds = TrainCrops(real_train, synth, int(cfg["items_per_epoch"]), imgsz, float(cfg["p_real"]))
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
