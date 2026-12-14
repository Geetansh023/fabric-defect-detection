"""Model definition for fabric defect classification.

A torchvision ResNet pretrained on ImageNet is used as a feature extractor. The
final fully connected layer is replaced with a small head that predicts the
fabric classes, and training runs in two stages:

  1. the backbone is frozen and only the new head is trained;
  2. the last residual block is unfrozen and fine-tuned at a lower learning rate.

That keeps training cheap on small datasets while still letting the deepest
features adapt to fabric textures.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = ("resnet18", "resnet34", "resnet50")

# Explicit weight enums keep this working across torchvision versions.
_PRETRAINED_WEIGHTS = {
    "resnet18": models.ResNet18_Weights.DEFAULT,
    "resnet34": models.ResNet34_Weights.DEFAULT,
    "resnet50": models.ResNet50_Weights.DEFAULT,
}


def build_model(
    backbone: str = "resnet18",
    num_classes: int = 4,
    dropout: float = 0.2,
    pretrained: bool = True,
) -> nn.Module:
    """Create a ResNet whose final layer predicts `num_classes` fabric classes."""
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Choose one of: {', '.join(SUPPORTED_BACKBONES)}."
        )

    weights = _PRETRAINED_WEIGHTS[backbone] if pretrained else None
    model = models.get_model(backbone, weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model


def freeze_backbone(model: nn.Module) -> nn.Module:
    """Freeze every parameter, then switch the new classifier head back on."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    return model


def unfreeze_last_block(model: nn.Module) -> nn.Module:
    """Stage two: also train the last residual stage (layer4) plus the head."""
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    return model


def get_target_layer(model: nn.Module) -> nn.Module:
    """Return the layer Grad-CAM should watch: the last residual block of layer4.

    It is the last convolutional stage, so it still has a spatial feature map
    (7x7 for a 224x224 input) instead of a single vector. Gradients flowing into
    that map say which regions of the image pushed the prediction, which is
    exactly what the heatmap needs.
    """
    return model.layer4[-1]


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters with requires_grad=True, for the optimizer."""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in trainable_parameters(model))


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: dict,
    epoch: int,
    val_accuracy: float,
) -> Path:
    """Write the weights plus the metadata needed to rebuild the model later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "backbone": config["model"]["backbone"],
        "num_classes": int(config["model"]["num_classes"]),
        "dropout": float(config["model"].get("dropout", 0.2)),
        "class_names": list(config["model"]["class_names"]),
        "image_size": int(config["dataset"]["image_size"]),
        "epoch": int(epoch),
        "val_accuracy": float(val_accuracy),
        "config": config,
    }
    torch.save(checkpoint, path)
    return path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Rebuild the model from a checkpoint file. Returns (model, checkpoint)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train one first with `python train.py`."
        )

    checkpoint = torch.load(path, map_location=device)
    class_names = checkpoint.get("class_names") or []
    num_classes = int(checkpoint.get("num_classes") or len(class_names) or 2)

    model = build_model(
        backbone=checkpoint.get("backbone", "resnet18"),
        num_classes=num_classes,
        dropout=float(checkpoint.get("dropout", 0.2)),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint
