"""Model definition: pretrained MobileNetV2 fine-tuned for 4-class OCT classification."""

import torch
import torch.nn as nn
from torchvision import models

from src import config


def build_model(
    name: str = "mobilenet_v2",
    num_classes: int = config.NUM_CLASSES,
    mode: str = "fine_tune",
    pretrained: bool = True,
    dropout: float = 0.5,
) -> nn.Module:
    """Load MobileNetV2 and replace its classifier head for 4 retinal classes."""
    weights = "DEFAULT" if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    # Replace the original 1000-class ImageNet head with our 4-class OCT head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )

    # Fine-tune: freeze early edge-detection layers, train the last feature blocks + classifier
    if mode == "fine_tune":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.features[14:].parameters():
            param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True

    return model


def get_gradcam_target_layer(model: nn.Module, name: str = "mobilenet_v2"):
    """Return the final convolutional block of MobileNetV2 for Grad-CAM heatmaps."""
    return model.features[-1]


def save_checkpoint(
    model: nn.Module, name: str, path, class_names=None, extra=None
) -> None:
    """Save trained model weights and class names to a .pt file."""
    torch.save(
        {
            "model_name": name,
            "state_dict": model.state_dict(),
            "class_names": class_names or config.CLASS_NAMES,
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    """Load saved weights into MobileNetV2 and switch to evaluation mode."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(
        num_classes=len(ckpt["class_names"]),
        pretrained=False,
        mode="full",
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["model_name"], ckpt["class_names"]