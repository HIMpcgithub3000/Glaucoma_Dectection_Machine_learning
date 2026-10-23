"""
Evaluation and diagnostic benchmarking suite for Multimodal Glaucoma Detection.
Calculates clinical accuracy, error rates, sensitivity, specificity, PPV, NPV,
macro F1, ROC-AUC, and exports full confusion matrix breakdown.
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

from glaucoma_detection.models import MultimodalTinyVGG
from glaucoma_detection.dataset import MultimodalDataset, get_transforms


def evaluate_model(
    model_path: str,
    data_csv: str,
    output_dir: str = "results",
    batch_size: int = 32,
    img_size: int = 224,
    device_str: str = "cpu"
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and "cuda" in device_str else "cpu")
    print(f"📊 Running model evaluation on device: {device}")

    # Load model checkpoint
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = MultimodalTinyVGG(num_classes=2, img_size=img_size).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load dataset
    df = pd.read_csv(data_csv)
    stats = checkpoint.get('stats', {
        'age_mean': float(df['age'].mean()),
        'age_std': float(df['age'].std()),
        'iop_mean': float(df['iop'].mean()),
        'iop_std': float(df['iop'].std())
    })

    _, val_tf, _, oct_val_tf = get_transforms(img_size)
    dataset = MultimodalDataset(
        df,
        fundus_transform=val_tf,
        oct_transform=oct_val_tf,
        age_mean=stats['age_mean'],
        age_std=stats['age_std'],
        iop_mean=stats['iop_mean'],
        iop_std=stats['iop_std'],
        img_size=img_size
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for fundus, oct_img, metadata, labels in loader:
            fundus = fundus.to(device)
            oct_img = oct_img.to(device)
            metadata = metadata.to(device)

            outputs = model(fundus, oct_img, metadata)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute Confusion Matrix Elements
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    # Metrics
    total = len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    error_rate = 1.0 - acc
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)  # Sensitivity
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0             # Specificity
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0             # Type I error rate
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0             # Type II error rate
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.5

    metrics = {
        "total_samples": int(total),
        "accuracy": float(acc),
        "error_rate": float(error_rate),
        "precision_ppv": float(prec),
        "recall_sensitivity": float(rec),
        "specificity_tnr": float(spec),
        "false_positive_rate_fpr": float(fpr),
        "false_negative_rate_fnr": float(fnr),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "roc_auc": float(auc),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        }
    }

    # Print summary table
    print("\n" + "="*60)
    print("📈 MULTIMODAL GLAUCOMA DETECTION — EVALUATION METRICS")
    print("="*60)
    print(f"Accuracy:                 {acc*100:.2f}%")
    print(f"Overall Error Rate:       {error_rate*100:.2f}%")
    print(f"Sensitivity (Recall):     {rec*100:.2f}%")
    print(f"Specificity (TNR):        {spec*100:.2f}%")
    print(f"Precision (PPV):          {prec*100:.2f}%")
    print(f"False Positive Rate (FPR):{fpr*100:.2f}%  (Type I Error)")
    print(f"False Negative Rate (FNR):{fnr*100:.2f}%  (Type II Error)")
    print(f"Macro F1 Score:           {macro_f1:.4f}")
    print(f"ROC-AUC:                  {auc:.4f}")
    print("-"*60)
    print(f"Confusion Matrix:\n{cm}")
    print("="*60)

    # Save metrics JSON
    json_path = os.path.join(output_dir, "evaluation_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"✅ Saved metrics to {json_path}")

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Glaucoma'],
                yticklabels=['Normal', 'Glaucoma'])
    plt.title(f"Confusion Matrix (Acc: {acc*100:.1f}%, Error: {error_rate*100:.1f}%)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"✅ Saved confusion matrix plot to {cm_path}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Trained Multimodal Glaucoma Model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--data_csv", type=str, required=True, help="Path to evaluation dataset CSV")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save output metrics")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--img_size", type=int, default=224, help="Image dimension")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        data_csv=args.data_csv,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        device_str=args.device
    )
