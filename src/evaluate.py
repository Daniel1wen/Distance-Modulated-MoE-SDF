"""Export aggregate test errors and validation histories without distributing geometry."""

import csv
import json
from pathlib import Path

import numpy as np


def summarize(truth, perturbed, prediction):
    truth = np.asarray(truth)
    if truth.shape != (16384,) or prediction.shape != truth.shape or perturbed.shape != truth.shape:
        raise ValueError("Expected 16,384 test queries")
    if perturbed.dtype != np.bool_ or perturbed.sum() != 8192:
        raise ValueError("Invalid sampling flags")
    errors = (prediction.astype(np.float64) - truth) ** 2
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite SDF error")
    groups = {"overall": np.ones_like(perturbed), "uniform": ~perturbed,
              "near": np.abs(truth) <= 0.02, "inside": truth < 0}
    row = {}
    for name, mask in groups.items():
        if not mask.any():
            raise ValueError("Empty group " + name)
        row[name + "_n"] = int(mask.sum())
        row[name + "_sse"] = float(errors[mask].sum())
    return row


def save_csv(path, rows):
    with Path(path).open("w", encoding="utf8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def export(records, work, destination):
    stats, histories = [], []
    for item in records:
        obj = item["object_id"]
        with np.load(work / "samples" / (obj + ".npz"), allow_pickle=False) as sample:
            for method in ("A", "B", "C1", "C2"):
                folder = work / "runs" / obj / method
                meta = json.loads((folder / "metrics.json").read_text())
                if meta["object_id"] != obj or meta["settings"]["seed"] != 41:
                    raise ValueError(f"Unexpected run at {folder}")
                fields = dict(category=item["category"], object_id=obj, method=method)
                with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
                    row = summarize(sample["test_sdf"], sample["test_perturbed_surface"], pred["test_sdf"])
                stats.append(dict(**fields, seed=41, device=meta["settings"]["device"],
                                  distance_lambda=meta["validation"].get("distance_lambda", ""), **row))
                with (folder / "history.csv").open(newline="") as f:
                    history = list(csv.DictReader(f))
                best = min(history, key=lambda r: float(r["val_mse"]))
                if int(best["step"]) != meta["validation"]["best_step"]:
                    raise ValueError(f"Validation checkpoint mismatch at {folder}")
                histories.extend(dict(**fields, **r) for r in history)
    destination.mkdir(exist_ok=True, parents=True)
    save_csv(destination / "errors.csv", stats)
    save_csv(destination / "history.csv", histories)
