"""
Complete training pipeline for Multimodal TinyVGG Glaucoma Detection.
Executes stratified dataset splitting, early stopping, LR scheduling,
model checkpointing, and metrics tracking.
"""

import os
import argparse
import json
import random
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from glaucoma_detection.models import MultimodalTinyVGG
from glaucoma_detection.dataset import create_dataloaders


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_pipeline(args):
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print(f"🚀 Initializing Training Pipeline on device: {device}")

    # Load dataset CSV
    if not os.path.exists(args.data_csv):
        raise FileNotFoundError(f"Dataset CSV not found at: {args.data_csv}")

    df = pd.read_csv(args.data_csv)
    print(f"Loaded dataset: {len(df)} total samples.")
    print(f"Class distribution:\n{df['label'].value_counts().to_dict()}")

    # Stratified 80/20 train/validation split
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=args.seed, stratify=df['label']
    )
    print(f"Training samples: {len(train_df)}, Validation samples: {len(val_df)}")

    # Dataloaders
    train_loader, val_loader, stats = create_dataloaders(
        train_df, val_df, batch_size=args.batch_size, img_size=args.img_size, num_workers=args.num_workers
    )

    # Save normalization stats for inference
    stats_file = os.path.join(args.save_dir, "metadata_stats.json")
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)

    # Initialize model
    model = MultimodalTinyVGG(num_classes=2, img_size=args.img_size).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"MultimodalTinyVGG initialized. Trainable parameters: {total_params:,}")

    # Criterion, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': []
    }

    best_val_acc = 0.0
    patience_counter = 0
    best_model_path = os.path.join(args.save_dir, "tinyvgg_multimodal_best.pth")

    for epoch in range(1, args.epochs + 1):
        # --- Training ---
        model.train()
        train_loss = 0.0
        train_preds, train_labels = [], []

        for fundus, oct_img, metadata, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            fundus = fundus.to(device)
            oct_img = oct_img.to(device)
            metadata = metadata.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(fundus, oct_img, metadata)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * fundus.size(0)
            preds = outputs.argmax(dim=1).cpu().numpy()
            train_preds.extend(preds)
            train_labels.extend(labels.cpu().numpy())

        train_loss = train_loss / len(train_loader.dataset)
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = [], []

        with torch.no_grad():
            for fundus, oct_img, metadata, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                fundus = fundus.to(device)
                oct_img = oct_img.to(device)
                metadata = metadata.to(device)
                labels = labels.to(device)

                outputs = model(fundus, oct_img, metadata)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * fundus.size(0)
                preds = outputs.argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_loader.dataset)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='macro', zero_division=0)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)

        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")

        scheduler.step(val_acc)

        # Checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_f1': val_f1,
                'stats': stats,
                'history': history
            }, best_model_path)
            print(f"  💾 Saved best model checkpoint to {best_model_path} (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"⏹️ Early stopping triggered at epoch {epoch} (no improvement for {args.patience} epochs).")
                break

    # Save history
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(args.save_dir, "training_history.csv"), index=False)
    print("Training pipeline finished successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multimodal TinyVGG for Glaucoma Detection")
    parser.add_argument("--data_csv", type=str, default="data/multimodal_dataset.csv", help="Path to multimodal dataset CSV")
    parser.add_argument("--save_dir", type=str, default="models", help="Directory to save model checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--img_size", type=int, default=224, help="Image input dimension")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--device", type=str, default="cuda", help="Target device (cuda or cpu)")
    args = parser.parse_args()

    train_pipeline(args)
