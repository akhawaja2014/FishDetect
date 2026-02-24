# 🐟 Fish Detection with YOLOv8

> **Automated underwater fish detection and counting using state-of-the-art YOLOv8 object detection model**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Latest-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-success)

## 📋 Overview

This project provides a complete end-to-end pipeline for detecting and counting fish in underwater imagery. Built on **YOLOv8**, a cutting-edge real-time object detection framework, it delivers:

- **High Accuracy**: mAP50 of **90.18%** on test set
- **Fast Inference**: Real-time detection on GPU and CPU
- **Production-Ready**: Complete pipeline from data exploration to inference
- **Easy Integration**: Simple Python API for custom applications

### Key Metrics
| Metric | Value |
|--------|-------|
| **mAP50** | 0.9018 |
| **mAP50-95** | 0.5423 |
| **Precision** | 0.8844 |
| **Recall** | 0.8537 |
| **F1 Score** | 0.8687 |

---

## ✨ Features

✅ **Complete ML Pipeline**
  - Data exploration & visualization
  - Model training with YOLOv8
  - Comprehensive evaluation metrics
  - Inference on images, batches, and videos

✅ **Easy to Use**
  - Step-by-step Python scripts
  - Clear configuration files
  - Well-documented codebase
  - Pre-trained model weights included

✅ **Production Ready**
  - GPU acceleration support
  - Confidence thresholding
  - NMS (Non-Maximum Suppression)
  - Batch processing capability

---

## 📁 Project Structure

```
.
├── data.yaml                    # Dataset configuration (classes, paths)
├── requirements.txt             # Python dependencies
├── yolov8s.pt                   # Pre-trained YOLOv8 small weights
├── test_metrics.json            # Model evaluation results
│
├── 01_explore_dataset.py        # Step 1: Visualize & understand data
├── 02_train.py                  # Step 2: Train YOLOv8 model
├── 03_evaluate.py               # Step 3: Evaluate on test set
├── 04_detect_count.py           # Step 4: Run inference & count fish
│
├── dataset/                     # Your dataset directory
│   ├── train/                   # 409 training images & labels
│   │   ├── images/
│   │   └── labels/
│   ├── valid/                   # 118 validation images & labels
│   │   ├── images/
│   │   └── labels/
│   └── test/                    # 59 test images & labels
│       ├── images/
│       └── labels/
│
└── runs/                        # Training outputs (models, logs, visualizations)
    └── detect/
        └── fish_detection/
```

**Dataset**: Annotated Underwater Fish Detection (Mendeley Data)
- **Total Images**: 586 (409 train, 118 valid, 59 test)
- **Classes**: 1 (fish)
- **Format**: YOLO format (.txt label files)

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- GPU recommended (CUDA 11.8+) but CPU-compatible
- ~2GB disk space for model & dataset

### 1. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/fish-detection.git
cd fish-detection

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate           # macOS/Linux
# OR
venv\Scripts\activate              # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Download the [Annotated Underwater Fish Detection Dataset](https://data.mendeley.com/datasets/b6bnfn7y8h/) and organize it as shown above in the Project Structure section.

### 3. Run the Pipeline

```bash
# Step 1: Explore your dataset
python 01_explore_dataset.py

# Step 2: Train the model (this will take time)
python 02_train.py

# Step 3: Evaluate on test set
python 03_evaluate.py

# Step 4: Run inference on new images
python 04_detect_count.py
```

---

## 📊 Detailed Usage

### Script 1: Explore Dataset
Visualize and understand your data before training.

```bash
python 01_explore_dataset.py
```

**Output:**
- Dataset statistics (number of images, classes, fish count distribution)
- Sample images with bounding boxes
- Class distribution visualizations
- Data quality insights

### Script 2: Train Model
Train YOLOv8 on your fish detection dataset.

```bash
python 02_train.py
```

**Configuration** (in `02_train.py`):
```python
MODEL_SIZE    = "s"          # nano/small/medium/large/xlarge
EPOCHS        = 10           # Number of training epochs
IMG_SIZE      = 640          # Input image size
BATCH_SIZE    = 8            # Batch size (reduce if OOM)
PATIENCE      = 20           # Early stopping patience
DEVICE        = "0"          # GPU device (0, 1, ...) or "cpu"
```

**Output:**
- Trained model weights: `runs/fish_detection/*/weights/best.pt`
- Training metrics and visualizations
- Confusion matrix

### Script 3: Evaluate Model
Comprehensive evaluation on test set.

```bash
python 03_evaluate.py
```

**Metrics Computed:**
- mAP50 & mAP50-95
- Precision, Recall, F1 Score
- Per-class performance
- Confusion matrix

### Script 4: Inference & Counting
Run detection on new images or videos.

```bash
python 04_detect_count.py
```

**Capabilities:**
- Detect fish in single image
- Batch process folder of images
- Process video files frame-by-frame
- Adjustable confidence and NMS thresholds
- Visualized output with bounding boxes

**Configuration** (in `04_detect_count.py`):
```python
WEIGHTS    = "./runs/fish_detection/*/weights/best.pt"
CONF_THRES = 0.25       # Confidence threshold
IOU_THRES  = 0.45       # NMS IoU threshold
IMG_SIZE   = 640        # Input size
```

---

## 🔧 Configuration

### data.yaml
Configure dataset paths and classes:
```yaml
path: ./dataset
train: train/images
val: valid/images
test: test/images

nc: 1                    # Number of classes
names:
  0: fish                # Class names
```

### Model Selection
Choose YOLOv8 variant based on your needs:

| Model | Speed | Accuracy | Params | Use Case |
|-------|-------|----------|--------|----------|
| **nano** | ⚡⚡⚡ | ⭐⭐ | 3.2M | Edge devices, real-time |
| **small** | ⚡⚡ | ⭐⭐⭐ | 11.2M | Balanced (recommended) |
| **medium** | ⚡ | ⭐⭐⭐⭐ | 26.4M | Higher accuracy |
| **large** | ◀ | ⭐⭐⭐⭐⭐ | 43.7M | Maximum accuracy |

---

## 📈 Performance

### Test Set Results
```
mAP50:     90.18%  (very good - most detections correct)
mAP50-95:  54.23%  (solid average precision at IoU thresholds)
Precision: 88.44%  (low false positives)
Recall:    85.37%  (catches most fish)
F1-Score:  86.87%  (excellent balance)
```

### Real-World Performance
- **Inference Speed**: ~20-40ms per image (GPU)
- **Throughput**: 25-50 FPS on modern GPU
- **Memory Usage**: ~2GB VRAM

---

## 🔄 Workflow

```
1. Data Exploration
   └─→ Understand dataset structure
       └─→ Identify any quality issues

2. Model Training
   └─→ Train on 409 images
       └─→ Validate on 118 images
           └─→ Auto-save best model

3. Evaluation
   └─→ Test on 59 held-out images
       └─→ Compute comprehensive metrics
           └─→ Analyze per-class performance

4. Inference
   └─→ Run on new underwater images
       └─→ Count detected fish
           └─→ Export results with visualizations
```

---

## 📦 Dependencies

All required packages are listed in `requirements.txt`:

```
ultralytics>=8.0.0      # YOLOv8 framework
opencv-python>=4.8.0    # Image processing
numpy>=1.24.0           # Numerical computing
matplotlib>=3.7.0       # Visualization
Pillow>=10.0.0          # Image handling
PyYAML>=6.0             # Configuration files
tqdm>=4.65.0            # Progress bars
```

**Installation:**
```bash
pip install -r requirements.txt
```

---

## 💡 Tips & Best Practices

### Training
- ✅ Start with YOLOv8-small for balanced performance
- ✅ Use GPU for faster training (10x speedup)
- ✅ Monitor validation loss for early stopping
- ✅ Increase EPOCHS for better convergence
- ⚠️ Reduce BATCH_SIZE if you run out of memory

### Inference
- ✅ Lower CONF_THRES to catch more fish (higher recall)
- ✅ Raise CONF_THRES to reduce false positives (higher precision)
- ✅ Adjust IOU_THRES for NMS aggressiveness
- ✅ Use larger IMG_SIZE for better accuracy (slower)

### Dataset
- ✅ Ensure balanced class distribution
- ✅ Use data augmentation for robustness
- ✅ Validate on diverse image conditions
- ⚠️ Avoid leakage between train/val/test sets

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **CUDA out of memory** | Reduce BATCH_SIZE or IMG_SIZE |
| **Low accuracy** | Train longer (increase EPOCHS), collect more data |
| **False positives** | Increase CONF_THRES for inference |
| **Missing detections** | Decrease CONF_THRES, use larger model |
| **Dataset not found** | Update paths in data.yaml and scripts |

---

## 📚 Additional Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)
- [YOLO Paper (YOLOv8)](https://arxiv.org/abs/2305.09972)
- [Dataset Source](https://data.mendeley.com/datasets/b6bnfn7y8h/)

---

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

---

## 🤝 Contributing

Contributions welcome! Please feel free to:
- Report bugs via GitHub Issues
- Submit pull requests with improvements
- Share results and use cases

---

## 📧 Contact & Support

For questions, issues, or suggestions:
- Open an [GitHub Issue](https://github.com/yourusername/fish-detection/issues)
- Reach out with your use case or results

---

## 🙏 Acknowledgments

- Dataset: Annotated Underwater Fish Detection (Mendeley Data)
- Framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Community: Open-source ML/CV community

---

**⭐ If you find this project useful, please consider starring it!**

### 2. Set your dataset path

Edit the `DATASET_ROOT` variable in each script to point to your dataset:

```python
DATASET_ROOT = "./dataset"    # Change this to your actual path
```

Also update `data.yaml`:
```yaml
path: ./dataset               # Change to your dataset root path
```

---

## 🚀 Workflow

### Step 1 — Explore the dataset
```bash
python 01_explore_dataset.py
```
Generates:
- `sample_train.png` — grid of images with bounding boxes
- `fish_density_distribution.png` — fish count histogram
- `bbox_size_distribution.png` — bounding box size scatter plot

---

### Step 2 — Train the model
```bash
python 02_train.py
```

Results saved to: `runs/fish_detection/yolov8s_run1/`
- `weights/best.pt` — best model (use this for inference)
- `weights/last.pt` — last epoch model
- `results.png` — training curves (loss, mAP, precision, recall)
- `confusion_matrix.png`
- `val_batch*.jpg` — validation predictions

**Training tips:**
| Model | Speed | Accuracy | Use when |
|-------|-------|----------|----------|
| `yolov8n` | Fastest | Lower | Quick experiments |
| `yolov8s` | Fast | Good | **Recommended start** |
| `yolov8m` | Medium | Better | If s isn't accurate enough |
| `yolov8l` | Slow | High | With GPU + more data |

---

### Step 3 — Evaluate on test set
```bash
python 03_evaluate.py
```
Outputs key metrics:
- **mAP@50** — primary detection metric
- **Precision / Recall / F1**
- Saves `test_metrics.json`

**What to expect on this dataset:**
- mAP@50 ≥ 0.70 = good
- mAP@50 ≥ 0.80 = great

---

### Step 4 — Run inference & count fish
```bash
# Single image
python 04_detect_count.py image path/to/fish_image.jpg

# Folder of images
python 04_detect_count.py folder path/to/image_folder/

# Video file
python 04_detect_count.py video path/to/underwater_video.mp4
```

---

## 🔧 Tuning Tips

### If mAP is low (< 0.60):
- Try a larger model: change `MODEL_SIZE = "m"` in `02_train.py`
- Increase epochs: `EPOCHS = 150`
- Reduce confidence threshold: `CONF_THRES = 0.15` in `04_detect_count.py`

### If training is slow / runs out of memory:
- Reduce batch size: `BATCH_SIZE = 8`
- Use a smaller model: `MODEL_SIZE = "n"`

### If you have too many false positives:
- Increase confidence: `CONF_THRES = 0.4`
- Increase IoU for NMS: `IOU_THRES = 0.6`

### Small dataset (586 images) — best practices:
- Always use pretrained weights (already done — `yolov8s.pt` = COCO pretrained)
- Keep mosaic augmentation ON (`mosaic=1.0`) — very effective for dense scenes
- Use early stopping (`patience=20`) to avoid overfitting

---

## 📊 Expected Output Files

| File | Description |
|------|-------------|
| `runs/fish_detection/yolov8s_run1/weights/best.pt` | Trained model weights |
| `runs/fish_detection/yolov8s_run1/results.png` | Training curves |
| `test_metrics.json` | Test set performance metrics |
| `sample_train.png` | Dataset visualization |
| `*_detected.jpg` | Annotated inference outputs |
| `video_count_timeline.png` | Fish count over video frames |
