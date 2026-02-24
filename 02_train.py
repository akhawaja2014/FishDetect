"""
Script 2: Train YOLOv8 on the Fish Detection Dataset
=====================================================
Requires: pip install ultralytics
"""

import os
import yaml
import torch
from pathlib import Path
from ultralytics import YOLO


# ──────────────────────────────────────────────
# CONFIG — edit these before running
# ──────────────────────────────────────────────
DATASET_ROOT  = "./dataset"         # Path to your dataset folder
DATA_YAML     = "./data.yaml"       # Path to your data.yaml file
OUTPUT_DIR    = "./runs"            # Where training results are saved

# Model size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
# For 586 images: start with 's' (good balance of speed & accuracy)
MODEL_SIZE    = "s"

EPOCHS        = 10
IMG_SIZE      = 640
BATCH_SIZE    = 8                  # Reduce to 8 if you run out of GPU memory
PATIENCE      = 20                  # Early stopping patience (epochs without improvement)
WORKERS       = 4                   # DataLoader workers (reduce to 2 on Windows)
DEVICE        = "0" if torch.cuda.is_available() else "cpu"
PROJECT_NAME  = "fish_detection"
RUN_NAME      = f"yolov8{MODEL_SIZE}_run1"


def check_environment():
    print("=" * 55)
    print("  ENVIRONMENT CHECK")
    print("=" * 55)
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU             : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM            : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Training device : {DEVICE}")
    print(f"  Model           : YOLOv8{MODEL_SIZE}")
    print(f"  Epochs          : {EPOCHS}")
    print(f"  Batch size      : {BATCH_SIZE}")
    print(f"  Image size      : {IMG_SIZE}×{IMG_SIZE}")
    print("=" * 55)


def verify_dataset(dataset_root, data_yaml):
    """Quick sanity check before training starts."""
    print("\n🔍 Verifying dataset structure...")
    root = Path(dataset_root)
    ok = True
    for split in ["train", "valid", "test"]:
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        n_imgs = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
        n_lbls = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
        status = "✅" if n_imgs > 0 and n_imgs == n_lbls else "⚠️ "
        if n_imgs == 0 or n_imgs != n_lbls:
            ok = False
        print(f"  {status} {split:6s}: {n_imgs} images, {n_lbls} labels")

    if not Path(data_yaml).exists():
        print(f"  ❌ data.yaml not found at: {data_yaml}")
        ok = False
    else:
        print(f"  ✅ data.yaml found: {data_yaml}")

    if not ok:
        raise FileNotFoundError(
            "Dataset structure has issues. Check paths and ensure images/labels counts match."
        )
    print("  ✅ Dataset looks good!\n")


def train():
    check_environment()
    verify_dataset(DATASET_ROOT, DATA_YAML)

    # Load a pretrained YOLOv8 model (COCO weights = great starting point)
    model_weights = f"yolov8{MODEL_SIZE}.pt"
    print(f"📥 Loading pretrained model: {model_weights}")
    model = YOLO(model_weights)

    print(f"\n🚀 Starting training → results will be saved to: {OUTPUT_DIR}/{PROJECT_NAME}/{RUN_NAME}")
    print("─" * 55)

    results = model.train(
        data       = DATA_YAML,
        epochs     = EPOCHS,
        imgsz      = IMG_SIZE,
        batch      = BATCH_SIZE,
        patience   = PATIENCE,        # Early stopping
        device     = DEVICE,
        workers    = WORKERS,
        project    = f"{OUTPUT_DIR}/{PROJECT_NAME}",
        name       = RUN_NAME,
        exist_ok   = True,

        # ── Optimizer ────────────────────────────
        optimizer  = "AdamW",         # AdamW works well for small datasets
        lr0        = 0.001,           # Initial learning rate
        lrf        = 0.01,            # Final lr = lr0 × lrf
        momentum   = 0.937,
        weight_decay = 0.0005,
        warmup_epochs = 3,

        # ── Augmentation (key for small datasets) ─
        hsv_h      = 0.015,           # Hue shift
        hsv_s      = 0.7,             # Saturation shift
        hsv_v      = 0.4,             # Value (brightness) shift
        degrees    = 10.0,            # Rotation
        translate  = 0.1,             # Translation
        scale      = 0.5,             # Scale
        shear      = 2.0,             # Shear
        flipud     = 0.3,             # Vertical flip probability
        fliplr     = 0.5,             # Horizontal flip probability
        mosaic     = 1.0,             # Mosaic augmentation (great for dense scenes)
        mixup      = 0.1,             # MixUp augmentation

        # ── Output ────────────────────────────────
        save       = True,            # Save best and last weights
        save_period = 10,             # Save checkpoint every N epochs
        plots      = True,            # Generate training plots
        verbose    = True,
    )

    print("\n✅ Training complete!")
    best_weights = f"{OUTPUT_DIR}/{PROJECT_NAME}/{RUN_NAME}/weights/best.pt"
    print(f"📦 Best model saved to: {best_weights}")
    return best_weights


if __name__ == "__main__":
    best_weights = train()
