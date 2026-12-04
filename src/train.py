"""Train MobileNetV2 on the retinal OCT dataset with validation tracking and early stopping.

Run from the project root:
    python -m src.train
"""

import argparse
import copy
import time

import torch
import torch.nn as nn

from src import config
from src.models import build_model, save_checkpoint
from src.preprocessing import get_class_names, get_dataloaders, load_oct_dataset
from src.utils import count_parameters, get_device, plot_history, save_json, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one pass over the dataset (trains if optimizer is given, else validates)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            seen += images.size(0)

    return total_loss / seen, correct / seen


def train_model(model, train_loader, val_loader, device, epochs=8, lr=1e-4, patience=4):
    """Train with Adam optimizer, CrossEntropyLoss, LR scheduling, and early stopping."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, wait = float("inf"), None, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)

        print(
            f"Epoch {epoch:02d}/{epochs} | Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} "
            f"| Val Loss: {va_loss:.4f} Acc: {va_acc:.4f}"
        )

        if va_loss < best_loss:
            best_loss, best_state, wait = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    history["train_time_sec"] = time.time() - start
    model.load_state_dict(best_state)
    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    set_seed()
    device = get_device()
    print("Using device:", device)

    dataset = load_oct_dataset()
    class_names = get_class_names(dataset)
    train_loader, val_loader, _ = get_dataloaders(dataset, batch_size=args.batch_size)

    model = build_model(num_classes=len(class_names), mode="fine_tune")
    print(f"Trainable parameters: {count_parameters(model):,}")

    model, history = train_model(
        model, train_loader, val_loader, device, epochs=args.epochs, lr=args.lr
    )

    run_name = "mobilenet_v2_fine_tune"
    save_checkpoint(model, "mobilenet_v2", config.MODEL_DIR / f"{run_name}.pt", class_names)
    save_json(history, config.RESULT_DIR / f"{run_name}_history.json")
    plot_history(history, run_name, config.FIGURE_DIR / f"{run_name}_curves.png")
    print(f"Saved model and training curves for {run_name}")


if __name__ == "__main__":
    main()
