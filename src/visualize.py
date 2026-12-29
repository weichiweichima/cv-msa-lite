"""Model visualization utilities: Grad-CAM and feature extraction."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM for a convolutional layer, implemented from first principles."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self.activations = output
        output.register_hook(self._save_gradients)

    def _save_gradients(self, grad):
        self.gradients = grad

    def __call__(self, image: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None
        with torch.enable_grad():
            logits = self.model(image)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[:, class_idx].sum()
            grads = torch.autograd.grad(score, self.activations, retain_graph=False)[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.numpy(), class_idx, torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    def close(self) -> None:
        self._handle.remove()


def extract_features(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Extract penultimate embeddings from MSA-LiteNet or PlainCNN."""
    if hasattr(model, "stage4"):
        x = model.stem(images)
        x = model.stage1(x)
        x = model.stage2(x)
        x = model.stage3(x)
        x = model.stage4(x)
        return model.pool(x).flatten(1)
    x = model.stem(images)
    x = model.features(x)
    return model.pool(x).flatten(1)
