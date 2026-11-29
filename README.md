# Retinal Disease Detection Using Deep Learning on OCT Images

**Author:** Yogesh (`meyogessh08`)  
**Repository:** `https://github.com/meyogessh08/oct-retinal-detection`  
**Disclaimer:** *This project is an educational and research prototype only and is not a clinical diagnostic tool. Predictions and saliency visualizations must never be used for medical screening or clinical decision-making.*

---

## 1. Problem Statement

Optical Coherence Tomography (OCT) is a non-invasive imaging modality widely used in ophthalmology to capture cross-sectional B-scans of retinal layers at micron-scale resolution. Manual interpretation of large OCT screening volumes is time-consuming and requires specialist expertise to distinguish subtle morphological changes across pathologies.

This project addresses four-class automated retinal OCT classification across:
* **CNV (Choroidal Neovascularization):** Abnormal new blood vessel growth beneath the retina, often accompanied by subretinal fluid or neovascular mounds.
* **DME (Diabetic Macular Edema):** Intraretinal fluid accumulation and cystoid thickening in the macula.
* **DRUSEN:** Extracellular lipid/protein deposits accumulating beneath the retinal pigment epithelium (RPE), creating focal elevations.
* **NORMAL:** Intact retinal layer architecture with a smooth foveal contour and no visible fluid cysts or subretinal deposits.

The engineering objective is to build an end-to-end, reproducible PyTorch pipeline that (1) establishes neural network fundamentals in NumPy, (2) compares a custom CNN trained from scratch against ImageNet-pretrained backbones (**MobileNetV2, ResNet18, VGG16, DenseNet121**), (3) evaluates regularization and hyperparameter ablations, (4) audits model behavior using confusion matrices, misclassification inspection, and **Grad-CAM**, and (5) deploys the selected model in a validated **Streamlit** prototype.

---

## 2. Dataset

Experiments use the Kermany et al. retinal OCT dataset (`zacharielegault/Kermany2017-OCT`), which is partitioned into an imbalanced training split and a class-balanced official test split:

| Split | CNV | DME | DRUSEN | NORMAL | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Training Split** | 37,205 (34.35%) | 11,348 (10.48%) | 8,616 (7.96%) | 51,140 (47.22%) | **108,309** |
| **Official Test Split** | 250 (25.00%) | 250 (25.00%) | 250 (25.00%) | 250 (25.00%) | **1,000** |

### Key Exploratory Data Analysis (EDA) Findings (`src/explore.py`)
* **Severe Training Class Imbalance:** `NORMAL` (51,140) and `CNV` (37,205) outnumber `DRUSEN` (8,616) by roughly $5.9\times$ and $4.3\times$, respectively.
* **Variable Image Dimensions & Grayscale Storage:** All inspected scans are stored in single-channel grayscale mode (`'L'`) across varying native resolutions, including `(512, 496)`, `(512, 512)`, `(768, 496)`, and `(1536, 496)`.
* **Scanner Border Artifacts:** Several scans exhibit rotated white or black triangular crop wedges along the edges resulting from clinical image registration/alignment.

![Class Distribution Across Training and Test Splits](outputs/figures/class_distribution.png)

![Representative OCT B-Scans Across Classes](outputs/figures/sample_images.png)

---

## 3. Preprocessing, Augmentation, and Data Leakage Statement

### Preprocessing Pipeline (`src/preprocessing.py`)
1. **Channel Conversion & Resizing:** Single-channel grayscale (`'L'`) scans are converted to 3-channel `'RGB'` for compatibility with ImageNet-pretrained architectures and resized to `224 × 224` pixels.
2. **Normalization:** Pretrained models use standard ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), whereas the custom CNN trained from scratch uses symmetric scaling (`mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`).
3. **Fault-Tolerant Loading:** `OCTDataset` wraps image decoding in a `try/except` fallback so a single corrupted image cannot crash a multi-epoch GPU training run.

### Anatomically Constrained Data Augmentation
Training-time augmentations are deliberately mild to preserve clinical morphology:
* Random horizontal flip (`p = 0.5`)
* Random affine transformation (`degrees = 5`, `translate = (0.05, 0.05)`, `scale = (0.95, 1.05)`)
* Mild brightness and contrast jitter (`brightness = 0.2`, `contrast = 0.2`)
* **No vertical flips or large rotations:** Retinal OCT B-scans have a fixed anatomical orientation (vitreous above, inner retinal layers, RPE, and choroid below); inverting the vertical axis produces anatomically invalid scans.

### Data Leakage Prevention & Patient-ID Caveat
* **Balanced Subsampling & Disjoint Splits:** To prevent majority-class dominance and keep GPU training tractable, `2,000` images per class (`8,000` total) are sampled for training and `500` images per class (`2,000` total) are sampled for validation from the raw training split using fixed seeds (`42` and `43`) with explicit index exclusion (`assert not set(train_idx) & set(val_idx)`).
* **Strict Test-Set Isolation:** The official `1,000`-image test split (`250`/class) is never used during training, validation, or hyperparameter selection, and is evaluated only once for final reporting.
* **Patient-Level Leakage Limitation:** The Hugging Face release of `Kermany2017-OCT` does not expose patient identifiers. Because multiple B-scans from the same patient eye may exist in the raw training pool, random image-level splitting between `train` and `val` cannot enforce patient-level grouping and may yield slightly optimistic validation accuracy. The held-out official test split serves as the unbiased benchmark.

---

## 4. NumPy Fundamentals

Before building PyTorch convolutional networks, core neural network mechanics were implemented from scratch in NumPy (`src/perceptron_numpy.py`) to verify forward propagation, weight/bias matrix operations, gradient updates, and non-linear activation behavior across **Sigmoid**, **Tanh**, and **ReLU**.

* **Key Observation:** ReLU avoids the saturation and vanishing-gradient plateaus seen with Sigmoid and Tanh on larger pre-activation magnitudes while remaining computationally inexpensive—motivating ReLU activations throughout the custom CNN architecture.

![NumPy Activation Function Comparison](outputs/figures/numpy_activation_comparison.png)

---

## 5. Custom CNN Architecture (`src/models.py`)

A lightweight convolutional neural network (`CustomCNN`) was designed and trained from scratch (`422,788` trainable parameters, `1.71 MB` checkpoint size):

* **Feature Extractor:** Four progressive convolutional blocks (`3 -> 32 -> 64 -> 128 -> 256` channels), each composed of `Conv2d(3×3, padding=1)` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d(2×2)`, reducing spatial dimensions from `224 × 224` to `14 × 14`.
* **Global Pooling & Classifier Head:** `AdaptiveAvgPool2d((1, 1))` flattens the 256 feature maps into a 256-dimensional vector, followed by `Dropout(p=0.3)` and a linear layer `Linear(256, 4)`.
* **Training Configuration:** Trained for 15 epochs on a Kaggle Tesla T4 GPU with batch size `64`, learning rate `1e-3`, AdamW weight decay `1e-4`, `ReduceLROnPlateau` scheduler, and early stopping.

### Baseline Custom CNN Results
* **Best Validation Accuracy:** `90.80%` (best validation loss `0.2777` at epoch 14)
* **Held-Out Test Accuracy:** **`93.90%`** (`0.9390` macro F1)

![Custom CNN Training and Validation Curves](outputs/figures/custom_cnn_scratch_curves.png)

---

## 6. Transfer Learning & Backbone Comparison

Four ImageNet-pretrained backbones (**ResNet18, MobileNetV2, DenseNet121, VGG16**) were adapted to the 4-class OCT task under three regimes:
1. **Feature Extraction (`resnet18_feature_extraction`):** Freeze all convolutional layers and train only the linear head (`2,052` trainable parameters, `6` epochs, `lr = 1e-3`).
2. **Partial Fine-Tuning (`_fine_tune`):** Unfreeze the final residual/inverted-residual/dense/conv stage plus the classifier head (`lr = 1e-4`, `8` epochs; `4` epochs for VGG16).
3. **Full Fine-Tuning (`resnet18_full`):** Unfreeze all `11,178,564` parameters of ResNet18 (`lr = 1e-4`, `8` epochs).

### Key Architectural Takeaways
* **Domain Shift Requires Feature Adaptation:** Frozen ImageNet features (`resnet18_feature_extraction`) plateau at **`76.4%`** test accuracy (with `DRUSEN` recall dropping to `0.42`), confirming that low-level natural-image filters do not transfer directly to grayscale speckle-textured OCT B-scans without adapting deeper feature representations.
* **Fine-Tuning Jumps Performance by +19–21%:** Unfreezing the upper layers of ResNet18 raises test accuracy from `76.4%` to **`95.4%`** (and **`96.1%`** with full fine-tuning), while fine-tuned **MobileNetV2** achieves the highest test accuracy at **`97.1%`** with only `1.69M` trainable parameters (`9.17 MB` on disk).

![MobileNetV2 Fine-Tuning Curves](outputs/figures/mobilenet_v2_fine_tune_curves.png)

![ResNet18 Full Fine-Tuning Curves](outputs/figures/resnet18_full_curves.png)

---

## 7. Regularization and Hyperparameter Ablations

Controlled single-factor ablations were conducted on `CustomCNN` (and ResNet18 feature extraction) to isolate the impact of dropout, L2 weight decay, batch normalization, learning rate, and batch size:

| Experiment Tag | Modification vs. Baseline | Trainable Params | Best Val Loss | Best Val Acc | Test Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `custom_cnn_scratch` (Baseline) | `dropout=0.3, wd=1e-4, BN=True, lr=1e-3, bs=64` | 422,788 | 0.2777 | 90.80% | 93.9% |
| `custom_cnn_scratch_nodrop` | Remove dropout (`dropout=0.0`, early stop ep 11) | 422,788 | 0.3673 | 86.95% | — |
| `custom_cnn_scratch_nol2` | Remove L2 weight decay (`weight_decay=0.0`) | 422,788 | 0.4008 | 86.45% | — |
| `custom_cnn_scratch_nobn` | Remove `BatchNorm2d` layers (`--no_batchnorm`) | 421,828 | 0.3625 | 87.70% | — |
| `custom_cnn_scratch_lr3e4` | Lower learning rate (`lr=3e-4`, early stop ep 10) | 422,788 | 0.5991 | 76.50% | — |
| `custom_cnn_scratch_bs32` | Smaller batch size (`batch_size=32`, 15 epochs) | 422,788 | **0.2090** | **93.20%** | **95.1%** |
| `resnet18_feature_extraction` | Frozen ResNet18 + `dropout=0.3` | 2,052 | 0.8248 | 69.40% | 76.4% |
| `resnet18_feature_extraction_nodrop` | Frozen ResNet18 + `dropout=0.0` | 2,052 | 0.7278 | 72.40% | 79.3% |

### Interpretation & Noise Caveats
* **Regularization & Normalization:** Removing dropout (`-3.85%` val acc), L2 weight decay (`-4.35%` val acc), or BatchNorm (`-3.10%` val acc) degrades validation stability and peak accuracy on the custom CNN. Conversely, on the underfitting frozen ResNet18 linear head (`2,052` parameters), removing dropout improves validation accuracy from `69.40%` to `72.40%` (and test accuracy from `76.4%` to `79.3%`) by reducing excessive regularization on a low-capacity head.
* **Single-Run Noise Caveat (`bs=32`):** Reducing batch size from `64` to `32` yielded `0.951` test accuracy vs. `0.939` for the baseline (`+1.2` percentage points, or 12 images out of 1,000). Because this reflects a single random seed on a 1,000-image test set, the two configurations should be interpreted as **performing similarly** rather than demonstrating a statistically significant improvement.

![Custom CNN Ablation Curves (No Dropout, No L2, No BatchNorm, Batch Size 32)](outputs/figures/custom_cnn_scratch_bs32_curves.png)

---

## 8. Evaluation and Error Analysis

### Master Test-Set Model Comparison (`1,000` Balanced Scans — `250` per Class)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Checkpoint Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mobilenet_v2_fine_tune`** | **0.971** | **0.9710** | **0.971** | **0.9710** | **9.17** |
| `resnet18_full` | 0.961 | 0.9633 | 0.961 | 0.9608 | 44.79 |
| `resnet18_fine_tune` | 0.954 | 0.9552 | 0.954 | 0.9537 | 44.80 |
| `vgg16_fine_tune` | 0.953 | 0.9561 | 0.953 | 0.9526 | 537.12 |
| `custom_cnn_scratch` | 0.939 | 0.9445 | 0.939 | 0.9390 | 1.71 |
| `densenet121_fine_tune` | 0.939 | 0.9423 | 0.939 | 0.9381 | 28.45 |
| `resnet18_feature_extraction_nodrop` | 0.793 | 0.8044 | 0.793 | 0.7858 | 44.80 |
| `resnet18_feature_extraction` | 0.764 | 0.7830 | 0.764 | 0.7480 | 44.80 |

*Statistical Tie Caveat:* On a 1,000-image evaluation set, the top four models (`mobilenet_v2_fine_tune` at `97.1%`, `resnet18_full` at `96.1%`, `resnet18_fine_tune` at `95.4%`, and `vgg16_fine_tune` at `95.3%`) fall within overlapping confidence intervals and are effectively tied in classification accuracy. **MobileNetV2** is chosen as the deployment model (`best_model.pt`) for its balance of top accuracy, compact `9.17 MB` footprint, and fast CPU inference.

### Per-Class Performance of MobileNetV2 (`mobilenet_v2_fine_tune`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **CNV** | 0.96 | 0.97 | 0.96 | 250 |
| **DME** | 0.98 | 0.99 | 0.98 | 250 |
| **DRUSEN** | 0.97 | 0.95 | 0.96 | 250 |
| **NORMAL** | 0.98 | 0.98 | 0.98 | 250 |
| **Overall / Macro Avg** | **0.97** | **0.97** | **0.97** | **1,000** |

![MobileNetV2 Confusion Matrix](outputs/figures/mobilenet_v2_fine_tune_confusion.png)

![Custom CNN Confusion Matrix](outputs/figures/custom_cnn_scratch_confusion.png)

### Misclassification Analysis (`src/error_analysis.py`)
* **Total Errors:** MobileNetV2 misclassified **29 out of 1,000** test images (`97.1%` accuracy).
* **Dominant Error Mode (`DRUSEN -> CNV`):** Exactly **8 of the 29** errors (`27.6%` of all mistakes) occurred when ground-truth `DRUSEN` scans were predicted as `CNV` (test indices: `[559, 603, 639, 650, 689, 694, 726, 729]`).
* **Confident vs. Uncertain Errors:** Four of those eight `DRUSEN -> CNV` errors (`#559`, `#639`, `#689`, `#729`) received softmax probabilities of **`0.97` or higher**, while the other four (`#603`, `#650`, `#694`, `#726`) scored between **`0.40` and `0.68`**. This demonstrates that raw softmax probability is not a reliable calibration of correctness.

![All 29 Misclassified Test Scans for MobileNetV2](outputs/figures/mobilenet_v2_misclassified_grid.png)

---

## 9. Explainability with Grad-CAM (`src/gradcam.py` & `src/run_gradcam.py`)

To verify whether MobileNetV2 relies on retinal pathology rather than scanner border artifacts, Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented from scratch on MobileNetV2's final convolutional block (`features[-1]`, $7 \times 7$ spatial grid):
1. **Forward & Backward Hooks:** Captures forward feature maps $A^k$ and class-logit gradients $\frac{\partial y^c}{\partial A^k}$, with an explicit `remove()` method detaching both hook handles to prevent hook accumulation across Streamlit reruns.
2. **Channel Importance Weights:** Global-average-pools gradients over spatial dimensions $(H, W)$ to obtain $\alpha_k^c$.
3. **Class-Discriminative Saliency:** Computes $\text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$ to retain regions positively supporting the predicted class.
4. **Upsampling & Overlay:** Min-max normalizes the $7 \times 7$ map to $[0, 1]$, bilinearly upsamples to $224 \times 224$, and blends with `COLORMAP_JET`.

### Qualitative Heatmap Findings (16 Inspected Scans)
* **Absence of Border Shortcutting:** Across correctly classified scans—including scans with prominent white or black rotated crop wedges (`#250`, `#251`, `#559`, `#729`)—saliency maps consistently localize over retinal tissue rather than borders or dark background. Most hotspots appear near the central macula where pathology occurs, while off-center lesions such as `#0` shift activation toward the right-hand lesion, indicating sensitivity to lesion location rather than a rigid center-only prior.
* **Correct Predictions (2 per class):** CNV (`#0`, `#1`) highlights subretinal neovascular mounds; DME (`#250`, `#251`) centers on intraretinal fluid cysts; DRUSEN (`#500`, `#501`) attends to RPE elevations; NORMAL (`#750`, `#751`) spans the smooth foveal contour.
* **`DRUSEN -> CNV` Errors (8 scans):** On 7 of the 8 errors, the model still focuses directly on prominent RPE bumps; a possible explanation is that large, confluent dome-shaped drusen visually resemble early subretinal CNV elevations (though Grad-CAM indicates *where* the model attended, not *why* it assigned the label). On scan **`#694`** (`0.40` confidence), the hotspot shifts to the far left edge, representing an edge-driven failure case.

![Grad-CAM Heatmaps on Correctly Classified Test Scans](outputs/figures/mobilenet_v2_gradcam_correct.png)

![Grad-CAM Heatmaps on DRUSEN to CNV Misclassifications](outputs/figures/mobilenet_v2_gradcam_drusen_to_cnv.png)

---

## 10. Computational Efficiency

Deployment suitability was benchmarked across Kaggle GPU training time, checkpoint storage footprint, and local laptop CPU (`Intel i5`) forward-pass inference latency (`src/benchmark_cpu.py`):

| Model | Kaggle T4 Training Time | Checkpoint Size (MB) | Local Laptop CPU Latency (ms / image) | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **`mobilenet_v2_fine_tune`** | 580.1 s (9.7 min) | **9.17** | **18 ms** | **97.1%** |
| `custom_cnn_scratch` | 1,143.4 s (19.1 min) | **1.71** | **27 ms** | 93.9% |
| `resnet18_fine_tune` | 573.2 s (9.6 min) | 44.80 | **49 ms** | 95.4% |
| `resnet18_full` | 618.1 s (10.3 min) | 44.79 | ~49 ms | 96.1% |
| `densenet121_fine_tune` | 663.8 s (11.1 min) | 28.45 | — | 93.9% |
| `vgg16_fine_tune` | 471.2 s (7.9 min) | 537.12 | — | 95.3% |

*(Note: The `inference_ms_per_image` column generated during Kaggle evaluation includes dataset Parquet image decoding overhead; the local CPU timings above measure pure model forward-pass inference on a single preprocessed scan.)*

MobileNetV2 achieves the fastest local CPU inference (`18 ms/image`, $>55$ FPS) and a `9.17 MB` footprint—nearly $59\times$ smaller than VGG16 (`537.12 MB`) and $4.9\times$ smaller than ResNet18 (`44.80 MB`).

---

## 11. Interactive Streamlit Application (`app.py`)

An interactive web prototype (`app.py`) was built with Streamlit and verified locally using `best_model.pt` (`mobilenet_v2_fine_tune.pt`).

### Key Features
* **Unified Input Validation (`validate_image`):** Enforces file size (`<= 10 MB`), valid image decoding (`UnidentifiedImageError` / `OSError` catch), minimum resolution (`>= 100 px` per side), aspect ratio (`0.5 <= w/h <= 4.0`), and grayscale check (rejecting RGB color photographs). Both uploaded files and bundled sample scans pass through the same validation function, with user uploads taking priority.
* **Two-Tab Interface:**
  * **Live scan:** Supports file upload or selection from 6 bundled test scans (4 correct scans plus labeled `DRUSEN -> CNV` cases `#559` and `#694`), displaying the predicted class, softmax confidence, local forward-pass latency (`time.perf_counter()`), a `< 70%` low-confidence caution banner, one-line hedged educational class descriptions, a probability bar chart, and a Grad-CAM overlay with an adjustable opacity (`alpha`) slider and automatic hook cleanup (`try/finally` + `cam_engine.remove()`).
  * **Model benchmark:** Displays the cached test comparison table (`st.cache_data`), local laptop CPU latency summary, statistical-tie caveat, and an interactive confusion-matrix viewer.

### Application Verification Test Table

| Input Case | Expected Behavior | Actual Result |
| :--- | :--- | :--- |
| `cnv_correct_0.png` (Test `#0`) | Predict `CNV` + display Grad-CAM | Predicted `CNV` (**[XX.X%]** confidence) + Grad-CAM on subretinal lesion |
| `dme_correct_250.png` (Test `#250`) | Predict `DME` + display Grad-CAM | Predicted `DME` (**99.8%** confidence) + Grad-CAM on fluid cyst |
| `drusen_correct_500.png` (Test `#500`) | Predict `DRUSEN` + display Grad-CAM | Predicted `DRUSEN` (**[XX.X%]** confidence) + Grad-CAM on RPE deposits |
| `normal_correct_750.png` (Test `#750`) | Predict `NORMAL` + display Grad-CAM | Predicted `NORMAL` (**[XX.X%]** confidence) + Grad-CAM on foveal contour |
| `drusen_to_cnv_error_694.png` (Test `#694`) | Trigger `< 70%` low-confidence warning | Predicted `CNV` (**[XX.X%]** confidence) + displayed *"Low confidence (< 70%) — interpret with caution."* |
| `color_photo.png` (RGB image) | Reject non-grayscale input | Rejected: *"Invalid input: This looks like a colour image, not a grayscale OCT scan."* |
| `tiny_16x16.png` (`16 × 16 px`) | Reject undersized image (`< 100 px`) | Rejected: *"Invalid input: Image is too small (16x16px)."* |
| `corrupt_text.png` (`.txt` renamed `.png`) | Reject unreadable/corrupted file | Rejected: *"Invalid input: This file could not be read as an image."* |
| `over_10mb.png` (`58.0 MB` file) | Reject oversized file (`> 10 MB`) | Rejected: *"Invalid input: File is larger than 10 MB."* |

![Streamlit App Live Scan View (DME Prediction and Grad-CAM)](outputs/figures/streamlit_live_scan_dme.png)

![Streamlit App Input Validation Error Handling](outputs/figures/streamlit_validation_error.png)

---

## 12. Limitations and Future Work

### Current Limitations
1. **Unreliable Softmax Calibration:** Four of the eight `DRUSEN -> CNV` errors (`#559`, `#639`, `#689`, `#729`) were predicted with `>= 0.97` softmax confidence. A `< 0.70` confidence warning acts only as a partial safeguard (catching 3 of the 8 errors) and cannot prevent confident misclassifications or out-of-distribution failures.
2. **Absence of Patient-Level Metadata:** Because `zacharielegault/Kermany2017-OCT` lacks patient IDs, validation splits were stratified at the image level rather than the patient level, and generalization across external OCT scanner manufacturers (e.g., Heidelberg Spectralis vs. Zeiss Cirrus vs. Topcon) remains untested.
3. **Coarse Grad-CAM Resolution & Edge Artifacts:** MobileNetV2's final feature map (`7 × 7`) produces coarse upsampled heatmaps, and rare edge-driven errors such as `#694` (`0.40` confidence) show sensitivity to peripheral image artifacts.
4. **Grayscale Heuristic Trade-Off:** The app's RGB channel-difference check reliably blocks color photographs, but will also reject valid clinical OCT exports saved with pseudo-color lookup tables (LUTs).

### Future Work
* **Patient-Grouped & Multi-Center Validation:** Evaluate on OCT datasets with patient identifiers and cross-device test cohorts to measure true clinical generalization.
* **Probability Calibration & Uncertainty Estimation:** Apply post-hoc temperature scaling or Monte Carlo dropout / deep ensembles to align predicted confidence with empirical accuracy.
* **Higher-Resolution Saliency & Multi-Label Support:** Incorporate higher-resolution attribution methods (e.g., Grad-CAM++ or LayerCAM) and extend the classifier to handle co-occurring retinal pathologies rather than mutually exclusive single-label predictions.
