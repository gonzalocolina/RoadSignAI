"""Do GTSRB crops show the same physical signs as GTSDB test?

For every GTSDB test box (15 % margin, like GTSRB crops) and every GTSRB training
track of the same class, take the best cosine similarity of ImageNet MobileNetV3
features over all frames of the track. Writes
outputs/metrics/gtsrb_gtsdb_test_overlap.json and a sheet of the closest pairs.

Result on 2026-11-19: identical signs (same pole, plate, light and background)
appear at every similarity above ~0.85, so no threshold separates "same sign"
from "same class". GTSRB is therefore not used to build detector training data.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from roadsignai import REPO_ROOT
from roadsignai.io import dump_json


def main() -> None:
    import torch
    from torchvision import models, transforms

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier = torch.nn.Identity()
    model.eval()
    tf = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    def embed(crops: list[np.ndarray]) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), 256):
                batch = torch.stack([tf(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops[i : i + 256]])
                out.append(torch.nn.functional.normalize(model(batch), dim=1))
        return torch.cat(out).numpy()

    gtsdb = REPO_ROOT / "data" / "raw" / "FullIJCNN2013"
    gtsrb = REPO_ROOT / "data" / "raw" / "GTSRB" / "Final_Training" / "Images"
    test: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for line in (gtsdb / "gt.txt").read_text(encoding="utf-8").splitlines():
        name, left, top, right, bottom, cls = line.split(";")
        if int(name[:5]) < 600:
            continue
        image = cv2.imread(str(gtsdb / name))
        left, top, right, bottom = map(int, (left, top, right, bottom))
        pad = int((right - left) * 0.15)
        test[int(cls)].append((name, image[max(0, top - pad) : bottom + pad, max(0, left - pad) : right + pad]))

    tracks: list[dict] = []
    for cls, items in sorted(test.items()):
        folder = gtsrb / f"{cls:05d}"
        rows = list(csv.DictReader((folder / f"GT-{cls:05d}.csv").open(encoding="utf-8"), delimiter=";"))
        feats = embed([cv2.imread(str(folder / r["Filename"])) for r in rows])
        track_ids = np.array([int(r["Filename"].split("_")[0]) for r in rows])
        sims = embed([crop for _, crop in items]) @ feats.T
        for track in sorted(set(track_ids.tolist())):
            sub = sims[:, track_ids == track]
            qi = int(np.unravel_index(sub.argmax(), sub.shape)[0])
            tracks.append({"class": cls, "track": track, "max_sim": float(sub.max()), "gtsdb_test_image": items[qi][0]})

    values = np.array([t["max_sim"] for t in tracks])
    summary = {
        "tracks_of_test_classes": len(tracks),
        "tracks_at_or_above": {str(th): int((values >= th).sum()) for th in (0.85, 0.9, 0.95)},
        "test_images_with_a_track_at_0.95": len({t["gtsdb_test_image"] for t in tracks if t["max_sim"] >= 0.95}),
        "conclusion": "Same physical signs at all similarities above ~0.85 (checked by eye). Do not build detector data from GTSRB.",
        "tracks": sorted(tracks, key=lambda t: -t["max_sim"]),
    }
    dump_json(REPO_ROOT / "outputs" / "metrics" / "gtsrb_gtsdb_test_overlap.json", summary)
    print({k: v for k, v in summary.items() if k != "tracks"})


if __name__ == "__main__":
    main()
