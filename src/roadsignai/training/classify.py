from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, load_yaml, repo_relative
from roadsignai.taxonomy import load_taxonomy


def _device(requested: str | int) -> torch.device:
    if str(requested) in {"cpu", "-1"}:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(n_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, n_classes)
    return model


def head_size(state_dict: dict) -> int:
    """Number of outputs a saved classifier was trained with.

    Output i is taxonomy id i. Ids are append-only, so a checkpoint trained
    before a class was added (v1: 36, without R-301 90) still loads; it just
    never predicts the newer ids.
    """
    return int(state_dict["classifier.3.weight"].shape[0])


def train_classifier(exp_path: Path) -> Path:
    cfg = load_yaml(exp_path)
    taxonomy = load_taxonomy()
    data_root = REPO_ROOT / cfg["data_root"]
    if not (data_root / "train").exists():
        raise FileNotFoundError(f"Classifier data missing at {data_root}")

    device = _device(cfg.get("device", 0))
    imgsz = int(cfg["imgsz"])
    train_tf = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.RandomRotation(12),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_root / "val", transform=eval_tf)
    class_to_idx = train_ds.class_to_idx
    # Align folder names (taxonomy keys) with stable class ids.
    key_to_id = {c.key: c.id for c in taxonomy.classes}

    train_loader = DataLoader(
        train_ds, batch_size=int(cfg["batch"]), shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg["batch"]), shuffle=False, num_workers=2, pin_memory=True
    )

    model = build_model(taxonomy.n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and bool(cfg.get("amp", True)))

    out_dir = REPO_ROOT / cfg.get("project", "runs/classify") / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    best_path = out_dir / "best.pt"
    patience = int(cfg.get("patience", 8))
    stale = 0

    def remap_labels(batch_labels: torch.Tensor, folder_classes: list[str]) -> torch.Tensor:
        mapped = []
        for idx in batch_labels.tolist():
            key = folder_classes[idx]
            mapped.append(key_to_id[key])
        return torch.tensor(mapped, device=device)

    folder_classes = train_ds.classes

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        running = 0.0
        n = 0
        for images, labels in tqdm(train_loader, desc=f"clf epoch {epoch}", leave=False):
            images = images.to(device, non_blocking=True)
            labels = remap_labels(labels, folder_classes)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * images.size(0)
            n += images.size(0)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = remap_labels(labels, val_ds.classes)
                logits = model(images)
                pred = logits.argmax(1)
                correct += (pred == labels).sum().item()
                total += labels.numel()
        acc = correct / max(total, 1)
        print(f"[clf] epoch {epoch} loss={running / max(n, 1):.4f} val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            stale = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "val_acc": acc,
                    "epoch": epoch,
                },
                best_path,
            )
        else:
            stale += 1
            if stale >= patience:
                print("[clf] early stopping")
                break

    dump_json(
        REPO_ROOT / "outputs" / "metrics" / f"{cfg['name']}_train.json",
        {
            "experiment": cfg["name"],
            "best": repo_relative(best_path),
            "val_acc": best_acc,
            "seconds": time.time(),
        },
    )
    return best_path
