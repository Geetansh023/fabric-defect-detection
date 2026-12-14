"""Dataset and configuration helpers for fabric defect classification.

Expected layout (one sub-folder per class, any number of images inside):

    <dataset.root>/
        train/
            good/       *.jpg, *.png, ...
            hole/
            patched/
            stain/
        val/
            good/
            ...

If you only have one folder of class sub-folders, build the split with:

    python dataset.py --source data/raw --destination data/fabric

This module also holds the small config helpers that the other scripts share,
so the repository stays flat.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Sequence

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# ImageNet statistics. The backbone was pretrained on ImageNet, so inputs have to
# be normalised the same way they were during pretraining.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_path(path: str | Path, base: str | Path | None = None) -> Path:
    """Return an absolute path. Relative paths resolve from the repository root."""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    base_dir = Path(base) if base is not None else Path(__file__).resolve().parent
    return (base_dir / path).resolve()


def load_config(path: str | Path = "config.yaml") -> dict:
    """Read config.yaml and return it as a dictionary."""
    config_path = resolve_path(path)
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} did not contain a YAML mapping")
    return config


def build_transforms(image_size: int):
    """Return (train_transform, eval_transform) for a given square image size.

    Training uses augmentation because fabric datasets are usually small: random
    crops, flips and mild colour jitter stop the model from memorising exact
    pixel patterns. Evaluation uses a deterministic resize and centre crop.
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(round(image_size * 1.14))),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


class FabricDataset(Dataset):
    """Folder-per-class image dataset, in the spirit of torchvision's ImageFolder.

    Label ids come from the position of the class name in `class_names` (taken
    from config.yaml) instead of alphabetical folder order, so a label means the
    same class during training, evaluation and inference.
    """

    def __init__(self, root: str | Path, class_names: Sequence[str], transform=None):
        self.root = Path(root)
        self.class_names = list(class_names)
        self.transform = transform

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset folder not found: {self.root}. "
                "Create one with `python dataset.py --source <raw folder> --destination <dataset root>`."
            )

        self.samples: list[tuple[Path, int]] = []
        missing = []
        for label, name in enumerate(self.class_names):
            class_dir = self.root / name
            if not class_dir.is_dir():
                missing.append(name)
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((path, label))

        if missing:
            raise FileNotFoundError(
                f"{self.root} is missing class folders: {', '.join(missing)}. "
                f"Expected one folder per class: {', '.join(self.class_names)}."
            )
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def class_counts(self) -> dict[str, int]:
        """Number of images per class, useful to spot an unbalanced dataset."""
        counts = {name: 0 for name in self.class_names}
        for _, label in self.samples:
            counts[self.class_names[label]] += 1
        return counts


def build_dataset(config: dict, split: str, train: bool = False) -> FabricDataset:
    """Build the dataset for one split ("train", "val" or "test")."""
    root = resolve_path(config["dataset"]["root"]) / split
    image_size = int(config["dataset"]["image_size"])
    train_transform, eval_transform = build_transforms(image_size)
    transform = train_transform if train else eval_transform
    return FabricDataset(root, config["model"]["class_names"], transform)


def build_loader(dataset, config: dict, shuffle: bool = False) -> DataLoader:
    """Wrap a dataset in a DataLoader using the batch settings from config."""
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(config["dataset"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )


def build_dataloaders(config: dict):
    """Return (train_loader, val_loader).

    Uses <root>/train and <root>/val when both exist. If only <root>/train
    exists, `dataset.val_fraction` of it is held out for validation, so the
    scripts still run on a single folder.
    """
    root = resolve_path(config["dataset"]["root"])
    class_names = config["model"]["class_names"]
    image_size = int(config["dataset"]["image_size"])
    train_transform, eval_transform = build_transforms(image_size)

    train_dir, val_dir = root / "train", root / "val"
    if not train_dir.is_dir():
        raise FileNotFoundError(
            f"Training folder not found: {train_dir}. "
            "Create one with `python dataset.py --source <raw folder> --destination <dataset root>`."
        )

    if val_dir.is_dir():
        train_dataset = FabricDataset(train_dir, class_names, train_transform)
        val_dataset = FabricDataset(val_dir, class_names, eval_transform)
    else:
        full_dataset = FabricDataset(train_dir, class_names, train_transform)
        val_fraction = float(config["dataset"].get("val_fraction", 0.2))
        indices = list(range(len(full_dataset)))
        random.Random(int(config["dataset"].get("seed", 42))).shuffle(indices)
        n_val = max(1, int(round(len(indices) * val_fraction)))
        n_val = min(n_val, len(indices) - 1)
        if n_val < 1:
            raise RuntimeError("Dataset is too small to hold out a validation split.")
        val_indices, train_indices = indices[:n_val], indices[n_val:]
        # Two identical scans of the same folder, so index i means the same
        # image in both datasets; only the transform differs.
        train_dataset = Subset(FabricDataset(train_dir, class_names, train_transform), train_indices)
        val_dataset = Subset(FabricDataset(train_dir, class_names, eval_transform), val_indices)
        print(
            f"[dataset] no val/ folder found: holding out {n_val} of {len(full_dataset)} "
            f"images from train/ for validation."
        )

    return build_loader(train_dataset, config, shuffle=True), build_loader(val_dataset, config, shuffle=False)


def split_folders(
    source: str | Path,
    destination: str | Path,
    val_fraction: float = 0.2,
    seed: int = 42,
    class_names: Sequence[str] | None = None,
    overwrite: bool = False,
) -> dict[str, dict[str, int]]:
    """Copy a single folder of class sub-folders into <destination>/train and <destination>/val.

    Images are copied, never moved, so the original folder is left untouched.
    Returns per-class counts for the new split.
    """
    source = Path(source).expanduser()
    destination = Path(destination).expanduser()

    if not source.is_dir():
        raise FileNotFoundError(f"Source folder not found: {source}")

    class_dirs = sorted(path for path in source.iterdir() if path.is_dir())
    if not class_dirs:
        raise FileNotFoundError(
            f"{source} has no sub-folders. Expected one sub-folder per class, for example 'good/', 'hole/'."
        )

    if class_names is not None:
        wanted = list(class_names)
        found = [path.name for path in class_dirs]
        missing = [name for name in wanted if name not in found]
        unexpected = [name for name in found if name not in wanted]
        if missing or unexpected:
            raise ValueError(
                "Folder names do not match model.class_names in config.yaml. "
                f"Missing: {missing or 'none'}. Unexpected: {unexpected or 'none'}."
            )
        class_dirs = [source / name for name in wanted]

    train_dir, val_dir = destination / "train", destination / "val"
    if not overwrite and train_dir.is_dir() and any(train_dir.iterdir()):
        raise FileExistsError(
            f"{train_dir} already contains files. Pass --overwrite to rebuild the split."
        )

    rng = random.Random(seed)
    counts: dict[str, dict[str, int]] = {}

    for class_dir in class_dirs:
        images = [
            path
            for path in sorted(class_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            print(f"[dataset] skipping '{class_dir.name}': no images inside")
            continue

        rng.shuffle(images)
        n_val = int(round(len(images) * val_fraction))
        if len(images) > 1:
            n_val = min(max(n_val, 1), len(images) - 1)
        else:
            n_val = 0
        val_images = images[:n_val]
        train_images = images[n_val:]

        for split_dir, files in (
            (train_dir / class_dir.name, train_images),
            (val_dir / class_dir.name, val_images),
        ):
            split_dir.mkdir(parents=True, exist_ok=True)
            for file_path in files:
                shutil.copy2(file_path, split_dir / file_path.name)

        counts[class_dir.name] = {"train": len(train_images), "val": len(val_images)}
        print(f"[dataset] {class_dir.name}: {len(train_images)} train, {len(val_images)} val")

    if not counts:
        raise RuntimeError(f"No images were copied out of {source}")

    print(f"[dataset] split written to {destination}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a train/val split from one folder of class sub-folders."
    )
    parser.add_argument("--source", required=True, help="Folder that contains one sub-folder per class")
    parser.add_argument(
        "--destination",
        default=None,
        help="Dataset root to create (default: dataset.root from config.yaml)",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of images used for validation")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed for a reproducible split")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild the split even if it already exists")
    args = parser.parse_args()

    config = load_config(args.config)
    destination = resolve_path(args.destination or config["dataset"]["root"])
    split_folders(
        source=args.source,
        destination=destination,
        val_fraction=args.val_fraction,
        seed=args.seed,
        class_names=config["model"]["class_names"],
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
