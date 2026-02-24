"""
Script 3: Evaluate the Trained Model
=====================================
Run after training to get detailed performance metrics on the test set.
"""

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
WEIGHTS   = "./runs/detect/runs/fish_detection/yolov8s_run1/weights/best.pt"
DATA_YAML = "./data.yaml"
IMG_SIZE  = 640
DEVICE    = "0" if torch.cuda.is_available() else "cpu"


def evaluate():
    print("=" * 55)
    print("  MODEL EVALUATION ON TEST SET")
    print("=" * 55)

    model = YOLO(WEIGHTS)

    # ── Run validation on the test split ──────
    metrics = model.val(
        data    = DATA_YAML,
        split   = "test",
        imgsz   = IMG_SIZE,
        device  = DEVICE,
        plots   = True,
        verbose = True,
        conf    = 0.25,    # Confidence threshold
        iou     = 0.5,     # IoU threshold for NMS
    )

    # ── Print key metrics ─────────────────────
    print("\n📊 RESULTS")
    print("─" * 40)
    print(f"  mAP@50      : {metrics.box.map50:.4f}")
    print(f"  mAP@50-95   : {metrics.box.map:.4f}")
    print(f"  Precision   : {metrics.box.mp:.4f}")
    print(f"  Recall      : {metrics.box.mr:.4f}")
    print(f"  F1 score    : {2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr + 1e-9):.4f}")
    print("─" * 40)

    # ── Save metrics to JSON ──────────────────
    results = {
        "mAP50"     : round(float(metrics.box.map50), 4),
        "mAP50-95"  : round(float(metrics.box.map), 4),
        "precision" : round(float(metrics.box.mp), 4),
        "recall"    : round(float(metrics.box.mr), 4),
        "f1"        : round(float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr + 1e-9)), 4),
    }
    with open("test_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n✅ Metrics saved to test_metrics.json")

    return metrics


if __name__ == "__main__":
    evaluate()
