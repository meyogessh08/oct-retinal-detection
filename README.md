# Retinal Disease Detection Using Deep Learning on OCT Images

## 1. Problem Statement

Optical Coherence Tomography (OCT) is a non-invasive imaging modality widely used in ophthalmology to capture cross-sectional B-scans of retinal layers at micron-scale resolution. Manual screening of large OCT volumes requires specialist expertise to distinguish subtle morphological changes across pathologies.

This project builds an end-to-end PyTorch and Streamlit pipeline for four-class retinal OCT classification across:
* **CNV (Choroidal Neovascularization):** Abnormal new blood vessel growth beneath the retina, often accompanied by subretinal fluid or neovascular mounds.
* **DME (Diabetic Macular Edema):** Intraretinal fluid accumulation and cystoid thickening in the macula.
* **DRUSEN:** Extracellular lipid/protein deposits accumulating beneath the retinal pigment epithelium (RPE), creating focal elevations.
* **NORMAL:** Intact retinal layer architecture with a smooth foveal contour and no visible fluid cysts or subretinal deposits.

---

## 2. Dataset & Preprocessing

Experiments use the Kermany et al. retinal OCT dataset (`zacharielegault/Kermany2017-OCT`), which consists of an imbalanced training split and a class-balanced official test split:

| Split | CNV | DME | DRUSEN | NORMAL | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Training Split** | 37,205 (34.35%) | 11,348 (10.48%) | 8,616 (7.96%) | 51,140 (47.22%) | **108,309** |
| **Balanced Training Subset** | 4,000 | 4,000 | 4,000 | 4,000 | **16,000** |
| **Balanced Validation Subset** | 500 | 500 | 500 | 500 | **2,000** |
| **Official Test Split** | 250 (25.00%) | 250 (25.00%) | 250 (25.00%) | 250 (25.00%) | **1,000** |

### Key Pipeline Details (`src/explore.py` & `src/preprocessing.py`)
* **Class Balancing & Disjoint Splits:** To prevent majority-class dominance, `4,000` images per class are sampled for training and `500` images per class for validation from the raw training split with explicit index exclusion (`assert not set(train_idx) & set(val_idx)`). The official `1,000`-image test split is isolated strictly for final evaluation.
* **Resizing & Normalization:** Single-channel grayscale (`'L'`) OCT scans are converted to 3-channel `'RGB'`, resized to `224 × 224` pixels, and normalized using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
* **Anatomically Constrained Augmentation:** Training applies mild horizontal flips (`p=0.5`), small affine shifts/rotations (`±5°`), and brightness/contrast jitter (`0.2`). Vertical flips are excluded because retinal OCT scans have a fixed anatomical top-to-bottom orientation.

![Class Distribution Across Training and Test Splits](outputs/figures/class_distribution.png)

![Representative OCT B-Scans Across Classes](outputs/figures/sample_images.png)

---

## 3. Model Architecture & Training (`src/models.py` & `src/train.py`)

We use **transfer learning with MobileNetV2** (`torchvision.models.mobilenet_v2`), pretrained on ImageNet:
* **Classifier Head:** Replaces the original 1,000-class head with `Dropout(0.5)` followed by `Linear(1280, 4)` for the four retinal classes.
* **Fine-Tuning Strategy:** Early edge-detection layers (`features[0:14]`) remain frozen, while the final feature blocks (`features[14:]`) and classifier head are fine-tuned so the network adapts to grayscale OCT speckle textures without overfitting.
* **Optimization:** Trained for 8 epochs with `CrossEntropyLoss`, the **Adam** optimizer (`lr=1e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau` learning-rate scheduling, and early stopping (`patience=4`).

![MobileNetV2 Fine-Tuning Curves](outputs/figures/mobilenet_v2_fine_tune_curves.png)

---

## 4. Test-Set Evaluation & Explainability (`src/evaluate.py` & `src/gradcam.py`)

Evaluated on the unseen `1,000`-image balanced test set (`250` images per class), **MobileNetV2** achieves **97.1% overall accuracy** (`0.971` macro F1-score) with a compact **`9.17 MB`** checkpoint size and **`~18 ms`** local CPU forward-pass latency per scan:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **CNV** | 0.96 | 0.97 | 0.96 | 250 |
| **DME** | 0.98 | 0.99 | 0.98 | 250 |
| **DRUSEN** | 0.97 | 0.95 | 0.96 | 250 |
| **NORMAL** | 0.98 | 0.98 | 0.98 | 250 |
| **Overall / Macro Avg** | **0.97** | **0.97** | **0.97** | **1,000** |

### Grad-CAM Saliency Verification
Gradient-weighted Class Activation Mapping (`src/gradcam.py`) hooks into MobileNetV2's final convolutional block (`model.features[-1]`) to highlight the retinal regions driving each prediction—verifying that decisions focus on subretinal mounds, fluid cysts, or RPE elevations rather than scanner border artifacts.

![MobileNetV2 Confusion Matrix](outputs/figures/mobilenet_v2_fine_tune_confusion.png)

![Grad-CAM Heatmaps on Correctly Classified Test Scans](outputs/figures/mobilenet_v2_gradcam_correct.png)

---

## 5. Interactive Streamlit Application (`app.py`)

The local web prototype (`app.py`) supports uploading custom OCT scans or selecting bundled test scans, validating image integrity (file size `<= 10 MB`, minimum resolution `>= 100 px`, aspect ratio, and grayscale check), and displaying real-time class probabilities alongside a Grad-CAM overlay.

![Streamlit App Live Scan View (DME Prediction and Grad-CAM)](outputs/figures/streamlit_live_scan_dme.png)

![Streamlit App Input Validation Error Handling](outputs/figures/streamlit_validation_error.png)

---

## 6. Project Structure & Quickstart

```text
oct-retinal-detection/
├── app.py                  # Interactive Streamlit classifier + Grad-CAM UI
├── requirements.txt        # Python dependencies
├── src/
│   ├── config.py           # Paths, dataset ID, image size, and hyperparameters
│   ├── explore.py          # Dataset class distribution and sample grid generation
│   ├── preprocessing.py    # Balanced splitting, transforms, and DataLoaders
│   ├── models.py           # MobileNetV2 fine-tuning definition & checkpoint I/O
│   ├── train.py            # Training loop with LR scheduling & early stopping
│   ├── evaluate.py         # Held-out test evaluation & confusion matrix export
│   ├── gradcam.py          # Grad-CAM forward/backward hook implementation
│   └── utils.py            # Seed, device detection, JSON & curve plotting helpers
└── outputs/
    ├── figures/            # Saved training curves, confusion matrix, and UI screenshots
    ├── models/             # Saved MobileNetV2 weights (.pt)
    └── sample_images/      # Bundled test scans for Streamlit demo


---

**Author:** Yogesh

**Disclaimer:** *This project is an educational and research prototype only and is not a clinical diagnostic tool. Predictions and saliency visualizations must never be used for medical screening or clinical decision-making.*


