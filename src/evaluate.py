"""Evaluate the trained MobileNetV2 model on the unseen test set.

Run from the project root:
    python -m src.evaluate
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src import config
from src.models import load_checkpoint
from src.preprocessing import get_dataloaders, load_oct_dataset
from src.utils import get_device, save_json


@torch.no_grad()
def predict(model, loader, device):
    """Run inference on the test DataLoader and return true/predicted labels + latency."""
    model.eval().to(device)
    y_true, y_pred = [], []
    start, total_images = time.time(), 0

    for images, labels in loader:
        outputs = model(images.to(device))
        y_pred.extend(outputs.argmax(1).cpu().tolist())
        y_true.extend(labels.tolist())
        total_images += images.size(0)

    sec_per_image = (time.time() - start) / total_images
    return np.array(y_true), np.array(y_pred), sec_per_image


def main():
    ckpt_path = config.MODEL_DIR / "mobilenet_v2_fine_tune.pt"
    device = get_device()

    model, _, class_names = load_checkpoint(ckpt_path, device)
    dataset = load_oct_dataset()
    _, _, test_loader = get_dataloaders(dataset)

    y_true, y_pred, sec_per_img = predict(model, test_loader, device)
    acc = accuracy_score(y_true, y_pred)

    print(f"\n=== MobileNetV2 Test Evaluation (Accuracy: {acc:.2%}) ===")
    print(f"Average inference speed: {sec_per_img * 1000:.2f} ms per image\n")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # Save classification report & confusion matrix
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    save_json(report, config.RESULT_DIR / "mobilenet_v2_fine_tune_report.json")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"MobileNetV2 Confusion Matrix (Acc = {acc:.1%})")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "mobilenet_v2_fine_tune_confusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
