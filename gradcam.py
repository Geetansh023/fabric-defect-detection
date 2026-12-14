"""Grad-CAM heatmaps for the fabric defect classifier.

Grad-CAM (Selvaraju et al., 2017) shows which parts of an image pushed the model
towards the predicted class. The implementation here is self-contained: two
hooks on the last convolutional block, no extra library to install.

Why the last convolutional layer (`model.layer4[-1]`):

  * it still holds a spatial feature map (7x7 for a 224x224 input) rather than a
    single vector, so every location can be traced back to a region of the image;
  * it holds the most high-level, class-specific features in the network, so its
    gradients say which of those features mattered for the prediction;
  * earlier layers keep finer detail but carry weaker class signal, and later
    layers have thrown the spatial layout away.

Usage:
    python gradcam.py --image sample.jpg
    python gradcam.py --image sample.jpg --checkpoint checkpoints/best_model.pt --output outputs/gradcam.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from dataset import build_transforms, load_config, resolve_path
from model import get_target_layer, load_checkpoint


class GradCAM:
    """Compute a Grad-CAM heatmap for one image.

    Two hooks are attached to the target layer:
      * a forward hook stores the activations A of the last conv block;
      * a backward hook stores the gradients dY/dA of the predicted class score.

    The weights are the spatial average of those gradients (one number per
    channel). The heatmap is the ReLU of the weighted sum of the activation
    channels: positive evidence for the class only.
    """

    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else get_target_layer(model)
        self.activations = None
        self.gradients = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activations),
            self.target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor, class_index: int | None = None):
        """Return (heatmap in [0, 1] as HxW numpy array, predicted class, probabilities)."""
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.clone().requires_grad_(True)

        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0].detach()

        if class_index is None:
            class_index = int(probabilities.argmax().item())

        logits[0, class_index].backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError(
                "Grad-CAM hooks did not fire. Check that the target layer is part of the forward pass."
            )

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # global average pooling
        cam = torch.relu((weights * self.activations).sum(dim=1))[0]

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), class_index, probabilities.cpu().numpy()

    def close(self) -> None:
        """Remove the hooks so the model can be reused without them."""
        for handle in self._handles:
            handle.remove()
        self._handles = []


def build_input_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    """Turn a PIL image into the normalised tensor the model expects."""
    _, eval_transform = build_transforms(image_size)
    return eval_transform(image.convert("RGB"))


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a Grad-CAM heatmap over the original image and return a PIL image."""
    base = np.asarray(image.convert("RGB"))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = cv2.resize(heatmap, (base.shape[1], base.shape[0]))

    blended = np.clip(base * (1 - alpha) + heatmap * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Grad-CAM heatmap for one image")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint to use (default: output.checkpoint from config.yaml)",
    )
    parser.add_argument("--output", default=None, help="Where to save the overlay image")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: picked automatically)")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    checkpoint_path = resolve_path(args.checkpoint or config["output"]["checkpoint"])
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    class_names = list(checkpoint.get("class_names") or config["model"]["class_names"])
    image_size = int(checkpoint.get("image_size") or config["dataset"]["image_size"])

    image_path = Path(args.image).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = Image.open(image_path).convert("RGB")

    tensor = build_input_tensor(image, image_size).to(device)
    gradcam = GradCAM(model)
    try:
        cam, class_index, probabilities = gradcam(tensor)
    finally:
        gradcam.close()

    overlay = overlay_heatmap(image, cam)
    output_path = (
        Path(args.output).expanduser()
        if args.output
        else resolve_path(config["output"]["output_dir"]) / f"gradcam_{image_path.stem}.jpg"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path)

    print(f"[gradcam] predicted class: {class_names[class_index]} ({probabilities[class_index]:.4f})")
    for index, name in enumerate(class_names):
        print(f"[gradcam]   {name}: {probabilities[index]:.4f}")
    print(f"[gradcam] overlay saved -> {output_path}")


if __name__ == "__main__":
    main()
