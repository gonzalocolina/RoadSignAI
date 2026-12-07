from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json, repo_relative
from roadsignai.taxonomy import load_taxonomy
from roadsignai.training.classify import build_model, head_size


def eval_classifier(weights: Path, data_root: Path | None = None, split: str = "test") -> dict:
    taxonomy = load_taxonomy()
    data_root = data_root or (REPO_ROOT / "data" / "processed" / "gtsrb_dgt")
    split_dir = data_root / split
    if not split_dir.exists():
        raise FileNotFoundError(split_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    model = build_model(head_size(ckpt["state_dict"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    ds = datasets.ImageFolder(split_dir, transform=tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
    key_to_id = {c.key: c.id for c in taxonomy.classes}
    folder_classes = ds.classes

    correct = 0
    total = 0
    per_class = {c.key: {"tp": 0, "n": 0} for c in taxonomy.classes}
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            mapped = torch.tensor(
                [key_to_id[folder_classes[int(i)]] for i in labels.tolist()],
                device=device,
            )
            pred = model(images).argmax(1)
            correct += (pred == mapped).sum().item()
            total += mapped.numel()
            for y, p in zip(mapped.tolist(), pred.tolist()):
                key = taxonomy.by_id(int(y)).key
                per_class[key]["n"] += 1
                if y == p:
                    per_class[key]["tp"] += 1

    acc = correct / max(total, 1)
    report = {
        "weights": repo_relative(weights),
        "split": split,
        "accuracy": acc,
        "n": total,
        "per_class_acc": {
            k: (v["tp"] / v["n"] if v["n"] else None) for k, v in per_class.items() if v["n"]
        },
        "val_acc_ckpt": ckpt.get("val_acc"),
    }
    dump_json(REPO_ROOT / "outputs" / "metrics" / f"{Path(weights).stem}_{split}.json", report)
    return report
