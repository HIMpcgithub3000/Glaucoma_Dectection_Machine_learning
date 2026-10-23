"""
Dataset definitions, transforms, and data loader pipelines for Multimodal Glaucoma Detection.
Handles:
  - Fundus RGB images
  - OCT scans (.npz, .npy, and standard image formats)
  - Patient tabular metadata (Age, IOP, Gender)
"""

import os
from typing import Tuple, Optional, Dict
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose, transforms.Compose, transforms.Compose]:
    """
    Returns train and validation transforms for Fundus (RGB) and OCT (Grayscale).
    """
    # Fundus Image Transforms (RGB)
    fundus_train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    fundus_val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # OCT Scan Transforms (Grayscale)
    oct_train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    oct_val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    return fundus_train_transform, fundus_val_transform, oct_train_transform, oct_val_transform


class MultimodalDataset(Dataset):
    """
    PyTorch Dataset loading synchronized Fundus images, OCT structural volumes,
    and patient clinical metadata for binary glaucoma classification.
    """
    def __init__(
        self,
        dataframe: pd.DataFrame,
        fundus_transform: Optional[transforms.Compose] = None,
        oct_transform: Optional[transforms.Compose] = None,
        age_mean: float = 0.0,
        age_std: float = 1.0,
        iop_mean: float = 0.0,
        iop_std: float = 1.0,
        img_size: int = 224
    ):
        self.df = dataframe.reset_index(drop=True)
        self.fundus_transform = fundus_transform
        self.oct_transform = oct_transform
        self.age_mean = age_mean
        self.age_std = age_std
        self.iop_mean = iop_mean
        self.iop_std = iop_std
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.df)

    def _load_oct(self, path: str) -> Image.Image:
        """
        Safely load OCT image representation.
        Supports .npz archives, .npy raw arrays, and standard image formats (.png, .jpg).
        """
        try:
            path_str = str(path).lower()
            if path_str.endswith('.npz'):
                npz = np.load(path, allow_pickle=True)
                key = list(npz.files)[0]
                arr = npz[key]
            elif path_str.endswith('.npy'):
                arr = np.load(path, allow_pickle=True)
            elif os.path.exists(path):
                return Image.open(path).convert('L')
            else:
                return Image.fromarray(np.zeros((self.img_size, self.img_size), dtype=np.uint8)).convert('L')

            # Normalize multidimensional array
            if arr.ndim == 3:
                # Sliced volume extraction (middle slice or mean projection)
                if arr.shape[2] >= 3:
                    arr = arr[:, :, arr.shape[2] // 2]
                elif arr.shape[0] > arr.shape[2]:
                    arr = arr[arr.shape[0] // 2, :, :]
                else:
                    arr = np.mean(arr, axis=-1)
            elif arr.ndim == 2:
                pass
            else:
                arr = np.squeeze(arr)

            arr = arr.astype(np.float32)
            arr_min, arr_max = arr.min(), arr.max()
            if arr_max - arr_min > 0:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
            else:
                arr = np.zeros_like(arr)

            return Image.fromarray(arr.astype(np.uint8)).convert('L')
        except Exception:
            return Image.fromarray(np.zeros((self.img_size, self.img_size), dtype=np.uint8)).convert('L')

    def _load_fundus(self, path: str) -> Image.Image:
        """Safely load Fundus RGB image with fallback."""
        try:
            if os.path.exists(path):
                return Image.open(path).convert('RGB')
            return Image.fromarray(np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)).convert('RGB')
        except Exception:
            return Image.fromarray(np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)).convert('RGB')

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]

        # 1. Fundus Image
        fundus = self._load_fundus(row['fundus_path'])
        if self.fundus_transform:
            fundus = self.fundus_transform(fundus)
        else:
            fundus = transforms.ToTensor()(fundus)

        # 2. OCT Image
        oct_img = self._load_oct(row['oct_path'])
        if self.oct_transform:
            oct_img = self.oct_transform(oct_img)
        else:
            oct_img = transforms.ToTensor()(oct_img)

        # 3. Clinical Metadata
        age_val = float(row.get('age', 50.0))
        iop_val = float(row.get('iop', 16.0))
        gender_val = str(row.get('gender', 'M')).strip().upper()

        age_norm = (age_val - self.age_mean) / (self.age_std + 1e-6)
        iop_norm = (iop_val - self.iop_mean) / (self.iop_std + 1e-6)
        gender_enc = 0.0 if gender_val == 'M' else 1.0

        metadata = torch.tensor([age_norm, iop_norm, gender_enc], dtype=torch.float32)

        # 4. Target Label (0: Normal, 1: Glaucoma)
        label = torch.tensor(int(row.get('label', 0)), dtype=torch.long)

        return fundus, oct_img, metadata, label


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 2,
    img_size: int = 224
) -> Tuple[DataLoader, DataLoader, Dict[str, float]]:
    """
    Creates train and validation DataLoaders with properly normalized metadata statistics.
    """
    f_train_tf, f_val_tf, o_train_tf, o_val_tf = get_transforms(img_size)

    # Compute metadata stats from training fold only (prevent data leakage)
    age_mean = float(train_df['age'].mean())
    age_std = float(train_df['age'].std()) if float(train_df['age'].std()) > 0 else 1.0
    iop_mean = float(train_df['iop'].mean())
    iop_std = float(train_df['iop'].std()) if float(train_df['iop'].std()) > 0 else 1.0

    stats = {
        'age_mean': age_mean,
        'age_std': age_std,
        'iop_mean': iop_mean,
        'iop_std': iop_std
    }

    train_ds = MultimodalDataset(
        train_df, f_train_tf, o_train_tf,
        age_mean, age_std, iop_mean, iop_std, img_size
    )
    val_ds = MultimodalDataset(
        val_df, f_val_tf, o_val_tf,
        age_mean, age_std, iop_mean, iop_std, img_size
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, stats
