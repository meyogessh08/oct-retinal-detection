"""Run Grad-CAM on MobileNetV2 for 2 correct samples per class and all DRUSEN->CNV errors."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset

from src import config
from src.gradcam import GradCAM, overlay_heatmap
from src.models import get_gradcam_target_layer, load_checkpoint
from src.preprocessing import get_transforms


def plot_pair_grid(samples, title: str, out_path: Path, cols_of_pairs: int = 2):
    """Plot each sample as [Original | Grad-CAM Overlay] side by side."""
    n = len(samples)
    rows = (n + cols_of_pairs - 1) // cols_of_pairs
    fig, axes = plt.subplots(
        rows, cols_of_pairs * 2, figsize=(cols_of_pairs * 5.6, rows * 2.8)
    )
    axes = np.atleast_2d(axes)

    for idx_plot, (ds_idx, pil_img, overlay, true_name, pred_name, conf) in enumerate(
        samples
    ):
        r = idx_plot // cols_of_pairs
        c = (idx_plot % cols_of_pairs) * 2
        orig_resized = pil_img.resize((config.IMAGE_SIZE, config.IMAGE_SIZE))

        axes[r, c].imshow(orig_resized)
        axes[r, c].set_title(f"#{ds_idx} Orig | T:{true_name}", fontsize=8)
        axes[r, c].axis("off")

        axes[r, c + 1].imshow(overlay)
        axes[r, c + 1].set_title(f"Grad-CAM | P:{pred_name} ({conf:.2f})", fontsize=8)
        axes[r, c + 1].axis("off")

    for idx_empty in range(n, rows * cols_of_pairs):
        r = idx_empty // cols_of_pairs
        c = (idx_empty % cols_of_pairs) * 2
        axes[r, c].axis("off")
        axes[r, c + 1].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ckpt_path = config.MODEL_DIR / "mobilenet_v2_fine_tune.pt"
    misclass_path = config.RESULT_DIR / "mobilenet_v2_fine_tune_misclassified.npy"
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    device = "cpu"
    model, name, class_names = load_checkpoint(ckpt_path, device=device)
    model.eval()

    test_ds = load_dataset(config.HF_DATASET_ID, split="test")
    try:
        ds_names = list(test_ds.features["label"].names)
        if ds_names:
            class_names = ds_names
    except Exception:
        pass

    transform = get_transforms(train=False, pretrained=True)
    mis_set = set(int(i) for i in np.load(misclass_path).tolist())

    # 1. Pick 2 correctly classified test images per class
    correct_by_cls = {c: [] for c in range(len(class_names))}
    with torch.no_grad():
        for i in range(len(test_ds)):
            if all(len(v) >= 2 for v in correct_by_cls.values()):
                break
            if i in mis_set:
                continue
            row = test_ds[i]
            true_id = int(row["label"])
            if len(correct_by_cls[true_id]) >= 2:
                continue
            pil_img = row["image"].convert("RGB")
            tensor = transform(pil_img).unsqueeze(0).to(device)
            pred_id = int(model(tensor).argmax(1).item())
            if pred_id == true_id:
                correct_by_cls[true_id].append(i)

    correct_indices = [idx for c in sorted(correct_by_cls) for idx in correct_by_cls[c]]

    # 2. Pick all DRUSEN -> CNV misclassified indices
    drusen_id = class_names.index("DRUSEN")
    cnv_id = class_names.index("CNV")
    drusen_to_cnv_indices = []
    with torch.no_grad():
        for i in sorted(mis_set):
            row = test_ds[i]
            if int(row["label"]) != drusen_id:
                continue
            pil_img = row["image"].convert("RGB")
            tensor = transform(pil_img).unsqueeze(0).to(device)
            pred_id = int(model(tensor).argmax(1).item())
            if pred_id == cnv_id:
                drusen_to_cnv_indices.append(i)

    print(f"Selected correct indices (2/class): {correct_indices}")
    print(
        f"Selected DRUSEN -> CNV indices ({len(drusen_to_cnv_indices)}): {drusen_to_cnv_indices}"
    )

    # 3. Run Grad-CAM (NO torch.no_grad() here — gradients are required!)
    target_layer = get_gradcam_target_layer(model, name)
    cam = GradCAM(model, target_layer)

    def explain_indices(indices):
        results = []
        for idx in indices:
            row = test_ds[int(idx)]
            pil_img = row["image"].convert("RGB")
            true_name = class_names[int(row["label"])]
            tensor = transform(pil_img).unsqueeze(0).to(device)
            heatmap, pred_id, probs = cam(tensor)  # explains top predicted class
            overlay = overlay_heatmap(pil_img, heatmap, alpha=0.4)
            results.append(
                (
                    int(idx),
                    pil_img,
                    overlay,
                    true_name,
                    class_names[pred_id],
                    float(probs[pred_id]),
                )
            )
        return results

    try:
        correct_samples = explain_indices(correct_indices)
        error_samples = explain_indices(drusen_to_cnv_indices)
    finally:
        cam.remove()

    plot_pair_grid(
        correct_samples,
        "MobileNetV2 Grad-CAM: 2 Correct Test Predictions per Class",
        config.FIGURE_DIR / "mobilenet_v2_gradcam_correct.png",
    )
    plot_pair_grid(
        error_samples,
        "MobileNetV2 Grad-CAM: All 8 DRUSEN -> CNV Misclassifications",
        config.FIGURE_DIR / "mobilenet_v2_gradcam_drusen_to_cnv.png",
    )
    plot_pair_grid(
        correct_samples + error_samples,
        "MobileNetV2 Grad-CAM: Correct (Top) & DRUSEN -> CNV Errors (Bottom)",
        config.FIGURE_DIR / "mobilenet_v2_gradcam_grid.png",
    )


if __name__ == "__main__":
    main()
