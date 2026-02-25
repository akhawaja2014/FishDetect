"""
Script 4: Run Inference & Count Fish
======================================
Use the trained model to detect and count fish in:
  - a single image
  - a folder of images
  - a video file
"""

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
WEIGHTS    = "./runs/detect/runs/fish_detection/yolov8s_run1/weights/best.pt"
CONF_THRES = 0.25       # Confidence threshold (lower = more detections, more false positives)
IOU_THRES  = 0.45       # NMS IoU threshold (lower = fewer overlapping boxes)
IMG_SIZE   = 640
DEVICE     = "0" if torch.cuda.is_available() else "cpu"

# Box drawing style
BOX_COLOR  = (0, 255, 0)    # Green bounding boxes
TEXT_COLOR = (0, 0, 0)      # Black text
BOX_THICK  = 2


# ══════════════════════════════════════════════
# 1. SINGLE IMAGE INFERENCE
# ══════════════════════════════════════════════
def detect_image(image_path, model, save=True):
    """
    Detect and count fish in a single image.
    Returns: annotated image (numpy array), fish count (int)
    """
    img_path = str(image_path)
    results = model(
        img_path,
        conf    = CONF_THRES,
        iou     = IOU_THRES,
        imgsz   = IMG_SIZE,
        device  = DEVICE,
        verbose = False,
    )

    result = results[0]
    fish_count = len(result.boxes)

    # Draw boxes on the image
    annotated = result.plot(
        conf      = True,    # Show confidence scores
        line_width = BOX_THICK,
        font_size  = 0.5,
    )

    # Add fish count overlay
    h, w = annotated.shape[:2]
    label = f"Fish count: {fish_count}"
    cv2.rectangle(annotated, (0, 0), (220, 40), (0, 0, 0), -1)
    cv2.putText(annotated, label, (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)

    if save:
        out_path = Path(img_path).stem + "_detected.jpg"
        cv2.imwrite(out_path, annotated)
        print(f"  ✅ Saved → {out_path}  (fish: {fish_count})")

    return annotated, fish_count


def run_on_image(image_path):
    model = YOLO(WEIGHTS)
    print(f"\n🐟 Running detection on: {image_path}")
    annotated, count = detect_image(image_path, model)

    # Display with matplotlib (RGB)
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    plt.title(f"Fish Detected: {count}", fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("inference_result.png", dpi=120, bbox_inches="tight")
    plt.show()
    print(f"  🐟 Total fish detected: {count}")


# ══════════════════════════════════════════════
# 2. BATCH INFERENCE ON A FOLDER
# ══════════════════════════════════════════════
def run_on_folder(folder_path, output_folder="./detections"):
    """
    Run detection on all images in a folder and produce a summary.
    """
    model = YOLO(WEIGHTS)
    folder = Path(folder_path)
    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)

    image_files = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
    if not image_files:
        print(f"No images found in {folder_path}")
        return

    print(f"\n🔍 Processing {len(image_files)} images in: {folder_path}")
    print("─" * 50)

    counts = []
    for img_path in image_files:
        annotated, fish_count = detect_image(img_path, model, save=False)
        out_path = output / img_path.name
        cv2.imwrite(str(out_path), annotated)
        counts.append((img_path.name, fish_count))

    # Summary
    total_fish = sum(c for _, c in counts)
    avg_fish   = total_fish / len(counts)
    max_fish   = max(c for _, c in counts)

    print("\n📊 BATCH SUMMARY")
    print("─" * 50)
    print(f"  Images processed : {len(image_files)}")
    print(f"  Total fish found : {total_fish}")
    print(f"  Avg fish/image   : {avg_fish:.1f}")
    print(f"  Max fish/image   : {max_fish}")
    print(f"  Annotated images : {output}/")

    # Plot distribution
    fish_counts = [c for _, c in counts]
    plt.figure(figsize=(8, 4))
    plt.hist(fish_counts, bins=range(0, max(fish_counts) + 2),
             color="steelblue", edgecolor="white")
    plt.xlabel("Fish count per image")
    plt.ylabel("Number of images")
    plt.title("Fish Detection Results — Count Distribution")
    plt.tight_layout()
    plt.savefig("batch_count_distribution.png", dpi=120, bbox_inches="tight")
    plt.show()

    return counts


# ══════════════════════════════════════════════
# 3. VIDEO INFERENCE
# ══════════════════════════════════════════════
def run_on_video(video_path, output_path="output_video.mp4"):
    """
    Run detection on a video file, annotate each frame, and save the output.
    Also plots fish count over time.
    """
    model  = YOLO(WEIGHTS)
    cap    = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"\n🎥 Processing video: {video_path}")
    print(f"   Resolution : {width}×{height}  |  FPS: {fps:.1f}  |  Frames: {total}")
    print("─" * 50)

    frame_counts = []
    frame_idx    = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  Processing frame {frame_idx}/{total} ({100*frame_idx/total:.1f}%)")

        results = model(
            frame,
            conf    = CONF_THRES,
            iou     = IOU_THRES,
            imgsz   = IMG_SIZE,
            device  = DEVICE,
            verbose = False,
        )

        result      = results[0]
        fish_count  = len(result.boxes)
        frame_counts.append(fish_count)

        annotated = result.plot(conf=True, line_width=BOX_THICK)
        label = f"Fish count: {fish_count}"
        cv2.rectangle(annotated, (0, 0), (230, 40), (0, 0, 0), -1)
        cv2.putText(annotated, label, (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)

        writer.write(annotated)

    cap.release()
    writer.release()

    print(f"\n✅ Video saved: {output_path}")
    print(f"   Avg fish/frame : {np.mean(frame_counts):.1f}")
    print(f"   Max fish/frame : {max(frame_counts)}")

    # Plot fish count timeline
    plt.figure(figsize=(12, 4))
    plt.plot(frame_counts, color="steelblue", linewidth=1.2)
    plt.axhline(np.mean(frame_counts), color="red", linestyle="--",
                label=f"Mean = {np.mean(frame_counts):.1f}")
    plt.xlabel("Frame number")
    plt.ylabel("Fish count")
    plt.title("Fish Count Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig("video_count_timeline.png", dpi=120, bbox_inches="tight")
    plt.show()

    return frame_counts


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    import sys

    print("🐟 Fish Detection Inference")
    print("Usage:")
    print("  python 04_detect_count.py image  <path/to/image.jpg>")
    print("  python 04_detect_count.py folder <path/to/folder/>")
    print("  python 04_detect_count.py video  <path/to/video.mp4>")
    print()

    if len(sys.argv) < 3:
        # Default: run on test split
        print("No arguments given — running on dataset test images as demo...\n")
        run_on_folder("./dataset/test/images", output_folder="./detections/test")
    else:
        mode = sys.argv[1].lower()
        path = sys.argv[2]

        if mode == "image":
            run_on_image(path)
        elif mode == "folder":
            run_on_folder(path)
        elif mode == "video":
            run_on_video(path)
        else:
            print(f"Unknown mode: {mode}. Use 'image', 'folder', or 'video'.")
