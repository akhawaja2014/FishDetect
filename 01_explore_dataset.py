"""
Script 1: Explore and Visualize the Fish Dataset
=================================================
Run this first to understand your data before training.
"""

import os
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from collections import defaultdict


# ──────────────────────────────────────────────
# CONFIG — update DATASET_ROOT to your local path
# ──────────────────────────────────────────────
DATASET_ROOT = "./dataset"   # <-- change this


def parse_yolo_label(label_path, img_w, img_h):
    """Convert normalized YOLO coords → absolute pixel bounding boxes."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = map(float, parts)
            x1 = int((cx - w / 2) * img_w)
            y1 = int((cy - h / 2) * img_h)
            x2 = int((cx + w / 2) * img_w)
            y2 = int((cy + h / 2) * img_h)
            boxes.append((int(cls), x1, y1, x2, y2))
    return boxes


def dataset_stats(dataset_root):
    """Print summary statistics for train / valid / test splits."""
    print("=" * 55)
    print("       DATASET STATISTICS")
    print("=" * 55)

    total_images = 0
    total_fish = 0

    for split in ["train", "valid", "test"]:
        img_dir = Path(dataset_root) / split / "images"
        lbl_dir = Path(dataset_root) / split / "labels"

        if not img_dir.exists():
            print(f"  [{split}] ⚠️  Not found: {img_dir}")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        fish_per_image = []

        for img_path in images:
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if lbl_path.exists():
                with open(lbl_path) as f:
                    count = sum(1 for line in f if line.strip())
            else:
                count = 0
            fish_per_image.append(count)

        n_images = len(images)
        n_fish = sum(fish_per_image)
        avg = np.mean(fish_per_image) if fish_per_image else 0
        mx = max(fish_per_image) if fish_per_image else 0

        print(f"\n  📂 {split.upper()}")
        print(f"     Images        : {n_images}")
        print(f"     Fish instances: {n_fish}")
        print(f"     Avg fish/image: {avg:.1f}")
        print(f"     Max fish/image: {mx}")

        total_images += n_images
        total_fish += n_fish

    print(f"\n  🐟 TOTAL Images: {total_images}")
    print(f"  🐟 TOTAL Fish  : {total_fish}")
    print("=" * 55)


def plot_sample_images(dataset_root, split="train", n=9, seed=42):
    """Display a grid of sample images with bounding boxes."""
    random.seed(seed)
    img_dir = Path(dataset_root) / split / "images"
    lbl_dir = Path(dataset_root) / split / "labels"

    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    if not images:
        print(f"No images found in {img_dir}")
        return

    samples = random.sample(images, min(n, len(images)))
    cols = 3
    rows = (len(samples) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = np.array(axes).flatten()

    for ax, img_path in zip(axes, samples):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        lbl_path = lbl_dir / (img_path.stem + ".txt")
        boxes = parse_yolo_label(str(lbl_path), w, h)

        ax.imshow(img)
        for _, x1, y1, x2, y2 in boxes:
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor="lime", facecolor="none"
            )
            ax.add_patch(rect)

        ax.set_title(f"{img_path.name}\n{len(boxes)} fish", fontsize=9)
        ax.axis("off")

    for ax in axes[len(samples):]:
        ax.axis("off")

    plt.suptitle(f"Sample Images — {split.upper()} split", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"sample_{split}.png", dpi=120, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved sample_{split}.png")


def plot_fish_density_distribution(dataset_root):
    """Plot histogram of fish count per image across all splits."""
    all_counts = defaultdict(list)

    for split in ["train", "valid", "test"]:
        img_dir = Path(dataset_root) / split / "images"
        lbl_dir = Path(dataset_root) / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.jpg"):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            count = 0
            if lbl_path.exists():
                with open(lbl_path) as f:
                    count = sum(1 for line in f if line.strip())
            all_counts[split].append(count)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = ["steelblue", "orange", "green"]

    for ax, (split, counts), color in zip(axes, all_counts.items(), colors):
        ax.hist(counts, bins=range(0, max(counts) + 2), color=color,
                edgecolor="white", alpha=0.85)
        ax.set_title(f"{split.upper()} — Fish per Image", fontweight="bold")
        ax.set_xlabel("Fish count")
        ax.set_ylabel("Number of images")
        ax.axvline(np.mean(counts), color="red", linestyle="--",
                   label=f"Mean={np.mean(counts):.1f}")
        ax.legend()

    plt.suptitle("Fish Density Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("fish_density_distribution.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("✅ Saved fish_density_distribution.png")


def plot_bbox_size_distribution(dataset_root):
    """Scatter plot of bounding box width vs height (in normalized units)."""
    widths, heights = [], []

    for split in ["train", "valid", "test"]:
        lbl_dir = Path(dataset_root) / split / "labels"
        if not lbl_dir.exists():
            continue
        for lbl_path in lbl_dir.glob("*.txt"):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        widths.append(float(parts[3]))
                        heights.append(float(parts[4]))

    plt.figure(figsize=(7, 6))
    plt.scatter(widths, heights, alpha=0.3, s=10, color="steelblue")
    plt.xlabel("Normalized Width")
    plt.ylabel("Normalized Height")
    plt.title("Bounding Box Size Distribution", fontweight="bold")
    plt.tight_layout()
    plt.savefig("bbox_size_distribution.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("✅ Saved bbox_size_distribution.png")


if __name__ == "__main__":
    dataset_stats(DATASET_ROOT)
    plot_sample_images(DATASET_ROOT, split="train", n=9)
    plot_fish_density_distribution(DATASET_ROOT)
    plot_bbox_size_distribution(DATASET_ROOT)
