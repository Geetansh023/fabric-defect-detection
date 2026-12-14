"""Train the fabric defect classifier.

Usage:
    python train.py
    python train.py --epochs 20 --fine-tune-epochs 10 --batch-size 16

Two stages, both driven by config.yaml:

  1. the backbone is frozen and only the new classifier head is trained;
  2. the last residual block is unfrozen and fine-tuned at a lower learning rate.

The best checkpoint (highest validation accuracy) is saved to
`output.checkpoint`, and the loss/accuracy curves go to
`output.output_dir/training_curves.png`.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless plotting: no display needed on a server
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from dataset import build_dataloaders, load_config, resolve_path
from model import (
    build_model,
    count_trainable_parameters,
    freeze_backbone,
    save_checkpoint,
    trainable_parameters,
    unfreeze_last_block,
)


def set_seed(seed: int) -> None:
    """Make a run reproducible as far as PyTorch allows."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch and return (mean loss, accuracy)."""
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Run one validation pass and return (mean loss, accuracy)."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  val", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


def plot_history(history: dict[str, list[float]], path: Path) -> None:
    """Save loss and accuracy curves for the whole run as one figure."""
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(epochs, history["train_loss"], label="train")
    left.plot(epochs, history["val_loss"], label="val")
    left.set_title("Loss")
    left.set_xlabel("epoch")
    left.set_ylabel("cross-entropy")
    left.legend()
    left.grid(alpha=0.3)

    right.plot(epochs, history["train_acc"], label="train")
    right.plot(epochs, history["val_acc"], label="val")
    right.set_title("Accuracy")
    right.set_xlabel("epoch")
    right.set_ylabel("accuracy")
    right.legend()
    right.grid(alpha=0.3)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fabric defect classifier")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs (stage 1)")
    parser.add_argument(
        "--fine-tune-epochs", type=int, default=None, help="Override training.fine_tune_epochs (stage 2)"
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: picked automatically)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.fine_tune_epochs is not None:
        config["training"]["fine_tune_epochs"] = args.fine_tune_epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size

    set_seed(int(config["dataset"].get("seed", 42)))

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[train] device: {device}")

    train_loader, val_loader = build_dataloaders(config)
    print(f"[train] batches per epoch: {len(train_loader)} train, {len(val_loader)} val")

    model = build_model(
        backbone=config["model"]["backbone"],
        num_classes=int(config["model"]["num_classes"]),
        dropout=float(config["model"].get("dropout", 0.2)),
        pretrained=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    checkpoint_path = resolve_path(config["output"]["checkpoint"])
    curve_path = resolve_path(config["output"]["output_dir"]) / "training_curves.png"

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_accuracy = -1.0
    best_epoch = 0
    completed_epochs = 0
    started = time.time()

    stages = [
        (
            "head",
            int(config["training"]["epochs"]),
            float(config["training"]["learning_rate"]),
            False,
        ),
        (
            "fine-tune",
            int(config["training"].get("fine_tune_epochs", 0)),
            float(config["training"].get("fine_tune_learning_rate", config["training"]["learning_rate"])),
            True,
        ),
    ]

    for stage_name, epochs, learning_rate, should_unfreeze in stages:
        if epochs <= 0:
            continue

        if should_unfreeze:
            unfreeze_last_block(model)
        else:
            freeze_backbone(model)

        optimizer = torch.optim.Adam(
            trainable_parameters(model),
            lr=learning_rate,
            weight_decay=float(config["training"].get("weight_decay", 0.0)),
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(config["training"].get("scheduler_step", 4)),
            gamma=float(config["training"].get("scheduler_gamma", 0.1)),
        )

        print(
            f"[train] stage '{stage_name}': {epochs} epochs, lr={learning_rate}, "
            f"trainable parameters={count_trainable_parameters(model):,}"
        )

        for stage_epoch in range(1, epochs + 1):
            train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_accuracy = validate(model, val_loader, criterion, device)
            scheduler.step()

            completed_epochs += 1
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_accuracy)
            history["val_acc"].append(val_accuracy)

            print(
                f"[train] {stage_name} epoch {stage_epoch}/{epochs} "
                f"(overall {completed_epochs}) - "
                f"train loss {train_loss:.4f} acc {train_accuracy:.4f} | "
                f"val loss {val_loss:.4f} acc {val_accuracy:.4f}"
            )

            if val_accuracy >= best_accuracy:
                best_accuracy = val_accuracy
                best_epoch = completed_epochs
                save_checkpoint(checkpoint_path, model, config, epoch=best_epoch, val_accuracy=best_accuracy)
                print(f"[train] saved new best checkpoint (val acc {val_accuracy:.4f}) -> {checkpoint_path}")

    plot_history(history, curve_path)
    print(f"[train] training curves -> {curve_path}")
    print(
        f"[train] finished in {(time.time() - started) / 60:.1f} min. "
        f"Best val accuracy {best_accuracy:.4f} at epoch {best_epoch}. Checkpoint: {checkpoint_path}"
    )


if __name__ == "__main__":
    main()
