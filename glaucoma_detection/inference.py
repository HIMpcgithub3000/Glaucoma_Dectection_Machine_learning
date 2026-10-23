"""
Single-patient clinical inference and explainable diagnostic reporting.
Accepts Fundus image, OCT scan, and clinical biomarkers (Age, IOP, Gender),
computes diagnostic class probability, and generates Grad-CAM attention heatmaps.
"""

import os
import argparse
import numpy as np
from PIL import Image

import torch

from glaucoma_detection.models import MultimodalTinyVGG
from glaucoma_detection.dataset import get_transforms
from glaucoma_detection.gradcam import GradCAM, overlay_cam_on_image


def load_inference_model(model_path: str = None, device: torch.device = torch.device("cpu"), img_size: int = 224):
    """Loads trained checkpoint or initializes model with default weights."""
    model = MultimodalTinyVGG(num_classes=2, img_size=img_size).to(device)
    stats = {
        'age_mean': 55.0,
        'age_std': 12.0,
        'iop_mean': 16.0,
        'iop_std': 4.5
    }

    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if 'stats' in checkpoint:
                stats = checkpoint['stats']
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        print(f"✅ Loaded trained weights from: {model_path}")
    else:
        print("⚠️ No trained checkpoint path specified or file not found. Running with initialized weights.")

    model.eval()
    return model, stats


def predict_glaucoma(
    fundus_path: str = "",
    oct_path: str = "",
    age: float = 60.0,
    iop: float = 21.0,
    gender: str = "M",
    model_path: str = None,
    device_str: str = "cpu",
    img_size: int = 224,
    save_gradcam: bool = False,
    gradcam_output_path: str = "gradcam_result.png"
):
    device = torch.device("cuda" if torch.cuda.is_available() and "cuda" in device_str else "cpu")
    model, stats = load_inference_model(model_path, device, img_size)

    # Prepare Fundus
    _, fundus_tf, _, oct_tf = get_transforms(img_size)
    if os.path.exists(fundus_path):
        fundus_pil = Image.open(fundus_path).convert('RGB')
    else:
        fundus_pil = Image.new('RGB', (img_size, img_size), color=(180, 50, 20))

    fundus_tensor = fundus_tf(fundus_pil).unsqueeze(0).to(device)

    # Prepare OCT
    if os.path.exists(oct_path):
        if oct_path.endswith('.npz'):
            npz = np.load(oct_path, allow_pickle=True)
            arr = npz[list(npz.files)[0]]
            if arr.ndim == 3:
                arr = arr[:, :, arr.shape[2] // 2]
            oct_pil = Image.fromarray(np.uint8(arr)).convert('L')
        elif oct_path.endswith('.npy'):
            arr = np.load(oct_path, allow_pickle=True)
            if arr.ndim == 3:
                arr = arr[:, :, arr.shape[2] // 2]
            oct_pil = Image.fromarray(np.uint8(arr)).convert('L')
        else:
            oct_pil = Image.open(oct_path).convert('L')
    else:
        oct_pil = Image.new('L', (img_size, img_size), color=128)

    oct_tensor = oct_tf(oct_pil).unsqueeze(0).to(device)

    # Prepare Metadata
    age_norm = (float(age) - stats['age_mean']) / (stats['age_std'] + 1e-6)
    iop_norm = (float(iop) - stats['iop_mean']) / (stats['iop_std'] + 1e-6)
    gender_enc = 0.0 if str(gender).strip().upper() == 'M' else 1.0
    meta_tensor = torch.tensor([[age_norm, iop_norm, gender_enc]], dtype=torch.float32).to(device)

    # Predict
    with torch.no_grad():
        logits = model(fundus_tensor, oct_tensor, meta_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred_class = int(np.argmax(probs))

    class_names = ["Normal (Healthy)", "Glaucoma"]
    result = {
        "prediction_class": pred_class,
        "prediction_label": class_names[pred_class],
        "probability_normal": float(probs[0]),
        "probability_glaucoma": float(probs[1]),
        "confidence": float(probs[pred_class]),
        "clinical_biomarkers": {
            "age": age,
            "intraocular_pressure_iop": iop,
            "gender": gender
        }
    }

    print("\n" + "="*50)
    print("👁️ CLINICAL GLAUCOMA PREDICTION RESULT")
    print("="*50)
    print(f"Prediction:            {result['prediction_label']}")
    print(f"Confidence:            {result['confidence']*100:.2f}%")
    print(f"Glaucoma Risk Prob:    {result['probability_glaucoma']*100:.2f}%")
    print(f"Normal Healthy Prob:   {result['probability_normal']*100:.2f}%")
    print("="*50)

    # Optional Grad-CAM explanation
    if save_gradcam:
        target_layer_fundus = model.fundus_encoder.conv_block_2[2]
        cam_generator = GradCAM(model, target_layer_fundus)
        cam_mask = cam_generator.generate_cam(
            fundus_tensor, oct_tensor, meta_tensor, target_class=pred_class
        )
        cam_generator.remove_hooks()

        overlaid, _ = overlay_cam_on_image(fundus_pil, cam_mask)
        Image.fromarray(overlaid).save(gradcam_output_path)
        print(f"✅ Saved Grad-CAM explanation heatmap to: {gradcam_output_path}")
        result['gradcam_saved_path'] = gradcam_output_path

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Glaucoma for Single Patient")
    parser.add_argument("--model", type=str, default="", help="Path to .pth checkpoint (optional)")
    parser.add_argument("--fundus", type=str, default="examples/sample_fundus.png", help="Path to fundus RGB image")
    parser.add_argument("--oct", type=str, default="examples/sample_oct.png", help="Path to OCT scan")
    parser.add_argument("--age", type=float, default=62.0, help="Patient age")
    parser.add_argument("--iop", type=float, default=24.5, help="Intraocular pressure in mmHg (normal: 10-21 mmHg)")
    parser.add_argument("--gender", type=str, default="M", choices=["M", "F"], help="Patient biological sex")
    parser.add_argument("--gradcam", action="store_true", help="Generate and save Grad-CAM heatmap")
    parser.add_argument("--out", type=str, default="examples/demo_gradcam_output.png", help="Output heatmap path")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    predict_glaucoma(
        fundus_path=args.fundus,
        oct_path=args.oct,
        age=args.age,
        iop=args.iop,
        gender=args.gender,
        model_path=args.model if args.model else None,
        device_str=args.device,
        save_gradcam=args.gradcam,
        gradcam_output_path=args.out
    )
