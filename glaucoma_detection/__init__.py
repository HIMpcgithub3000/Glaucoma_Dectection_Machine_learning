"""
Glaucoma Detection via Multimodal Deep Learning and Explainable AI (Grad-CAM).
"""

from .models import TinyVGG, MetadataMLP, MultimodalTinyVGG
from .dataset import MultimodalDataset, get_transforms, create_dataloaders
from .gradcam import GradCAM, overlay_cam_on_image
from .inference import predict_glaucoma

__version__ = "1.0.0"
__author__ = "Himanshu Sharma"
__all__ = [
    "TinyVGG",
    "MetadataMLP",
    "MultimodalTinyVGG",
    "MultimodalDataset",
    "get_transforms",
    "create_dataloaders",
    "GradCAM",
    "overlay_cam_on_image",
    "predict_glaucoma"
]
