"""Evaluate a trained checkpoint.

Usage:
    python evaluate.py                       # validation split from config.yaml
    python evaluate.py --split test          # any split folder that exists
    python evaluate.py --checkpoint checkpoints/best_model.pt

Prints overall accuracy and a per-class classification report, and saves a
confusion matrix image to `output.output_dir/confusion_matrix_<split>.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from dataset import build_dataset, build_loader, load_config, resolve_path
from model import load_checkpoint


def collect_predictions(model, loader, device):
    """Return (true labels, predicted labels) for the whole loader."""
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluate", leave=False):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    return targets, predictions


def plot_confusion_matrix(matrix: np.ndarray, class_names: list[str], path: Path, title: str) -> None:
    """Save the confusion matrix as a readable image with counts in each cell."""
    n_classes = len(class_names)
    figure, axis = plt.subplots(figsize=(1.8 * n_classes + 3, 1.5 * n_classes + 2))

    image = axis.imshow(matrix, cmap="Blues")
    axis.set_title(title)
    axis.set_xlabel("predicted class")
    axis.set_ylabel("true class")
    axis.set_xticks(range(n_classes), labels=class_names, rotation=45, ha="right")
    axis.set_yticks(range(n_classes), labels=class_names)

    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row in range(n_classes):
        for column in range(n_classes):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained fabric defect checkpoint")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint to evaluate (default: output.checkpoint from config.yaml)",
    )
    parser.add_argument("--split", default="val", help="Which split folder to evaluate on (default: val)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: picked automatically)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint_path = resolve_path(args.checkpoint or config["output"]["checkpoint"])
    model, checkpoint = load_checkpoint(checkpoint_path, device)

    class_names = list(checkpoint.get("class_names") or config["model"]["class_names"])
    configured_names = list(config["model"]["class_names"])
    if set(class_names) != set(configured_names):
        raise ValueError(
            f"The checkpoint was trained on {class_names} but config.yaml lists {configured_names}. "
            "Use a config whose model.class_names match the checkpoint."
        )

    dataset = build_dataset(config, args.split)
    loader = build_loader(dataset, config, shuffle=False)
    print(f"[evaluate] {len(dataset)} images from split '{args.split}' at {dataset.root}")
    print(f"[evaluate] checkpoint: {checkpoint_path} (epoch {checkpoint.get('epoch')})")

    targets, predictions = collect_predictions(model, loader, device)
    labels = list(range(len(class_names)))

    accuracy = float(np.mean(np.array(targets) == np.array(predictions))) if targets else 0.0
    print(f"\n[evaluate] accuracy: {accuracy:.4f} ({len(targets)} images)\n")
    print(
        classification_report(
            targets,
            predictions,
            labels=labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(targets, predictions, labels=labels)
    matrix_path = resolve_path(config["output"]["output_dir"]) / f"confusion_matrix_{args.split}.png"
    plot_confusion_matrix(matrix, class_names, matrix_path, f"Confusion matrix ({args.split}, acc {accuracy:.2%})")
    print(f"[evaluate] confusion matrix -> {matrix_path}")


if __name__ == "__main__":
    main()
