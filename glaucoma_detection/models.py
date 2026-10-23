"""
Neural network architectures for Multimodal Glaucoma Detection.
Combines 3 branches:
  1. Fundus Image Encoder (TinyVGG, 3 channels RGB)
  2. OCT Scan Encoder (TinyVGG, 1 channel Grayscale)
  3. Clinical Metadata MLP (Age, IOP, Gender)
Followed by late fusion for binary classification (Normal vs Glaucoma).
"""

import torch
import torch.nn as nn
from typing import Tuple


class TinyVGG(nn.Module):
    """
    TinyVGG convolutional neural network feature extractor.
    Consists of 2 convolutional blocks (each with 2 Conv2D + ReLU + MaxPool2D)
    followed by a dense feature projection layer.
    """
    def __init__(
        self,
        in_channels: int = 3,
        hidden_units: int = 64,
        out_features: int = 128,
        img_size: int = 224
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_units = hidden_units
        self.out_features = out_features
        self.img_size = img_size

        # Conv Block 1: [B, C, H, W] -> [B, hidden, H/2, W/2]
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Conv Block 2: [B, hidden, H/2, W/2] -> [B, hidden*2, H/4, W/4]
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units * 2, hidden_units * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Feature map size calculation after 2 pool layers (factor of 4 reduction)
        downsampled_spatial = self.img_size // 4
        feature_size = downsampled_spatial * downsampled_spatial * (hidden_units * 2)

        # Fully connected projection
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_size, out_features),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Conv blocks and feature projection.
        Args:
            x: Tensor of shape [B, C, H, W]
        Returns:
            features: Tensor of shape [B, out_features]
        """
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.fc(x)
        return x


class MetadataMLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) for patient clinical tabular biomarkers:
    - Normalized Age
    - Normalized Intraocular Pressure (IOP)
    - Encoded Gender (0 = Male, 1 = Female)
    """
    def __init__(
        self,
        in_features: int = 3,
        hidden_units: int = 32,
        out_features: int = 16,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_units, out_features),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, 3]
        Returns:
            features: Tensor of shape [B, out_features]
        """
        return self.mlp(x)


class MultimodalTinyVGG(nn.Module):
    """
    Multimodal Early/Late Fusion Architecture for Glaucoma Detection.
    Fuses:
      - Fundus RGB imaging (128-d embedding)
      - OCT structural scan (128-d embedding)
      - Clinical tabular metadata (16-d embedding)
    Total concatenated feature dimension: 272-d
    Final classification head outputs binary logits: [Normal, Glaucoma].
    """
    def __init__(
        self,
        num_classes: int = 2,
        img_size: int = 224,
        fundus_channels: int = 3,
        oct_channels: int = 1,
        hidden_units: int = 64,
        fusion_dropout_1: float = 0.4,
        fusion_dropout_2: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes

        # Modality Branch 1: Fundus Retinal Image Encoder
        self.fundus_encoder = TinyVGG(
            in_channels=fundus_channels,
            hidden_units=hidden_units,
            out_features=128,
            img_size=img_size
        )

        # Modality Branch 2: OCT Structural Scan Encoder
        self.oct_encoder = TinyVGG(
            in_channels=oct_channels,
            hidden_units=hidden_units,
            out_features=128,
            img_size=img_size
        )

        # Modality Branch 3: Clinical Biomarkers MLP
        self.metadata_encoder = MetadataMLP(
            in_features=3,
            hidden_units=32,
            out_features=16
        )

        # Late Fusion Classifier Head
        fusion_dim = 128 + 128 + 16  # 272 features
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(fusion_dropout_1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(fusion_dropout_2),
            nn.Linear(64, num_classes)
        )

    def forward(
        self,
        fundus: torch.Tensor,
        oct_scan: torch.Tensor,
        metadata: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass combining all three modalities.
        Args:
            fundus: Tensor of shape [B, 3, H, W]
            oct_scan: Tensor of shape [B, 1, H, W]
            metadata: Tensor of shape [B, 3]
        Returns:
            logits: Tensor of shape [B, num_classes]
        """
        fundus_feat = self.fundus_encoder(fundus)
        oct_feat = self.oct_encoder(oct_scan)
        meta_feat = self.metadata_encoder(metadata)

        combined = torch.cat([fundus_feat, oct_feat, meta_feat], dim=1)
        logits = self.fusion(combined)
        return logits
