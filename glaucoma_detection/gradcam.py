"""
Gradient-weighted Class Activation Mapping (Grad-CAM) for Multimodal Glaucoma Detection.
Generates explainable visual attention heatmaps indicating retinal nerve fiber layer (RNFL),
optic disc cupping, and neuroretinal rim features influencing model classification.
"""

from typing import Tuple, Optional, Union
import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

import matplotlib.pyplot as plt
import matplotlib.cm as cm

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Grad-CAM: Visual Explanations from Deep Networks.
    Attaches forward and backward hooks to target convolutional layers.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.forward_hook = target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(
        self,
        fundus: torch.Tensor,
        oct_scan: torch.Tensor,
        metadata: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generates 2D Grad-CAM heatmap for the target layer.
        Args:
            fundus: [1, 3, H, W]
            oct_scan: [1, 1, H, W]
            metadata: [1, 3]
            target_class: int or None (if None, uses argmax predicted class)
        Returns:
            cam: 2D numpy array [H, W] normalized in [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(fundus, oct_scan, metadata)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass on target score
        score = output[0, target_class]
        score.backward(retain_graph=True)

        gradients = self.gradients[0]  # [C, H', W']
        activations = self.activations[0]  # [C, H', W']

        # Global average pooling of gradients: alpha_k = (1/Z) * sum(grad)
        weights = torch.mean(gradients, dim=(1, 2), keepdim=True)  # [C, 1, 1]

        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=0)  # [H', W']

        # ReLU to keep only positive contributions towards target class
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()

        # Normalize between 0 and 1
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np

    def remove_hooks(self):
        """Clean up registered hooks."""
        self.forward_hook.remove()
        self.backward_hook.remove()


def overlay_cam_on_image(
    image: Union[np.ndarray, Image.Image],
    cam_mask: np.ndarray,
    alpha: float = 0.5,
    colormap_name: str = "jet"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Overlays a Grad-CAM heatmap onto a base image.
    Works with OpenCV if available, or pure PIL + Matplotlib CMAP as fallback.
    Args:
        image: PIL Image or numpy array [H, W, 3]
        cam_mask: 2D numpy array [h, w] with values in [0, 1]
        alpha: Blend ratio for heatmap
        colormap_name: Matplotlib colormap or CV2 colormap
    Returns:
        overlaid_img: RGB uint8 image [H, W, 3]
        heatmap_colored: RGB uint8 heatmap [H, W, 3]
    """
    if isinstance(image, Image.Image):
        img_np = np.array(image.convert('RGB'))
    else:
        img_np = image.copy()
        if img_np.ndim == 2:
            img_np = np.stack([img_np] * 3, axis=-1)
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)

    H, W = img_np.shape[:2]

    # Resize CAM mask to image dimensions
    if HAS_CV2:
        resized_cam = cv2.resize(cam_mask, (W, H))
        cam_uint8 = np.uint8(255 * resized_cam)
        heatmap_colored = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    else:
        cam_pil = Image.fromarray((cam_mask * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
        resized_cam = np.array(cam_pil) / 255.0
        cmap = cm.get_cmap(colormap_name)
        heatmap_colored = (cmap(resized_cam)[:, :, :3] * 255).astype(np.uint8)

    # Blend
    overlaid = np.float32(heatmap_colored) * alpha + np.float32(img_np) * (1.0 - alpha)
    overlaid = np.clip(overlaid, 0, 255).astype(np.uint8)

    return overlaid, heatmap_colored
