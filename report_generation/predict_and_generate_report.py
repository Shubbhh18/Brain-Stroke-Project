from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Ensure project root is on PYTHONPATH when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from explainability.gradcam import GradCAM, find_last_conv_layer, overlay_heatmap_on_image
from hybrid_model.hybrid_predictor import HybridPredictor
from report_generation.report_templates import ReportInputs, render_report_text
from segmentation.attention_unet import AttentionUNet
from segmentation.visualize import highlight_lesion, overlay_mask
from utils.io import load_json, load_yaml, make_project_paths
from utils.seed import get_device
from utils.transforms import build_classification_transforms, build_segmentation_transforms

def _read_rgb_uint8(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _apply_albu_to_tensor(img_rgb: np.ndarray, transform) -> torch.Tensor:
    out = transform(image=img_rgb)["image"]  # HWC float32 normalized
    x = out.transpose(2, 0, 1).astype(np.float32)
    x = torch.from_numpy(x).unsqueeze(0)  # 1x3xHxW
    return x


@torch.no_grad()
def _run_segmentation(
    img_rgb: np.ndarray,
    seg_ckpt: Path,
    device: torch.device,
    input_size: int,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    model = AttentionUNet(in_channels=3, out_channels=1, base=32).to(device)
    ckpt = torch.load(seg_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tf = build_segmentation_transforms(input_size=input_size, is_train=False)
    x = _apply_albu_to_tensor(img_rgb, tf).to(device)
    logits = model(x)
    prob = torch.sigmoid(logits).cpu().numpy()[0, 0]
    mask = (prob >= threshold).astype(np.uint8)
    return prob, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--image", required=True, help="Path to CT slice image (png/jpg)")
    ap.add_argument("--hybrid_config", default=None, help="Path to outputs/hybrid/hybrid_config.json")
    ap.add_argument("--seg_ckpt", default=None, help="Path to best segmentation checkpoint (optional)")
    ap.add_argument("--no_gradcam", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    paths = make_project_paths(Path(".").resolve(), cfg["project"]["output_dir"])
    device = get_device(cfg["project"]["device"])

    img_path = Path(args.image)
    img_rgb = _read_rgb_uint8(img_path)

    # Load hybrid config (created after training all classifiers)
    hybrid_path = Path(args.hybrid_config) if args.hybrid_config else (paths.outputs / "hybrid" / "hybrid_config.json")
    hybrid_cfg = load_json(hybrid_path)
    predictor = HybridPredictor(hybrid_cfg, device_pref=str(cfg["project"]["device"]))

    # Preprocess image for each model in the hybrid
    tf_a = build_classification_transforms(
        input_size=predictor.model_a.input_size,
        is_train=False,
        rotate_limit=int(cfg["augmentation"]["rotate_limit"]),
        hflip_p=float(cfg["augmentation"]["hflip_p"]),
        contrast_limit=float(cfg["augmentation"]["contrast_limit"]),
        gauss_noise_var_limit=tuple(cfg["augmentation"]["gauss_noise_var_limit"]),
    )
    tf_b = build_classification_transforms(
        input_size=predictor.model_b.input_size,
        is_train=False,
        rotate_limit=int(cfg["augmentation"]["rotate_limit"]),
        hflip_p=float(cfg["augmentation"]["hflip_p"]),
        contrast_limit=float(cfg["augmentation"]["contrast_limit"]),
        gauss_noise_var_limit=tuple(cfg["augmentation"]["gauss_noise_var_limit"]),
    )

    x_a = _apply_albu_to_tensor(img_rgb, tf_a)
    x_b = _apply_albu_to_tensor(img_rgb, tf_b)
    proba = predictor.predict_proba(x_a, x_b)
    pred_idx = int(np.argmax(proba))
    pred_name = predictor.class_names[pred_idx]
    conf = float(proba[pred_idx])
    stroke_detected = pred_name != "Normal"

    ts = time.strftime("%Y%m%d_%H%M%S")
    base = f"report_{img_path.stem}_{ts}"
    out_dir = paths.reports / base
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save input copy
    cv2.imwrite(str(out_dir / "input.png"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    gradcam_path = None
    if (not args.no_gradcam) and predictor.model_a.model_key in {"resnet50", "efficientnet_b4"}:
        # Grad-CAM for model A if CNN
        model = predictor.model_a.model
        try:
            target_layer = find_last_conv_layer(model)
            cam = GradCAM(model, target_layer=target_layer)
            heatmap = cam(x_a.to(predictor.device), class_idx=pred_idx)
            overlay = overlay_heatmap_on_image(img_rgb, heatmap, alpha=0.45)
            gradcam_path = str(out_dir / "gradcam_overlay.png")
            cv2.imwrite(gradcam_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        except Exception:
            gradcam_path = None

    # Segmentation (optional if checkpoint exists)
    seg_overlay_path = None
    seg_mask_path = None
    seg_ckpt = Path(args.seg_ckpt) if args.seg_ckpt else None
    if seg_ckpt is not None and seg_ckpt.exists():
        prob, mask01 = _run_segmentation(
            img_rgb=img_rgb,
            seg_ckpt=seg_ckpt,
            device=device,
            input_size=int(cfg["segmentation"]["input_size"]),
            threshold=float(cfg["segmentation"]["threshold"]),
        )
        seg_mask_path = str(out_dir / "seg_mask.png")
        cv2.imwrite(seg_mask_path, (mask01 * 255).astype(np.uint8))
        ov = overlay_mask(img_rgb, mask01, color=(255, 0, 0), alpha=0.35)
        seg_overlay_path = str(out_dir / "seg_overlay.png")
        cv2.imwrite(seg_overlay_path, cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        hl = highlight_lesion(img_rgb, mask01)
        cv2.imwrite(str(out_dir / "seg_highlight.png"), cv2.cvtColor(hl, cv2.COLOR_RGB2BGR))

    report = ReportInputs(
        stroke_detected=stroke_detected,
        stroke_type=f"{pred_name} Stroke" if stroke_detected else "Normal",
        confidence=conf,
        gradcam_path=gradcam_path,
        segmentation_overlay_path=seg_overlay_path,
        segmentation_mask_path=seg_mask_path,
    )
    txt = render_report_text(report)
    (out_dir / "report.txt").write_text(txt, encoding="utf-8")

    summary = {
        "prediction": {"class": pred_name, "confidence": conf, "proba": proba.tolist()},
        "outputs": {
            "report_txt": str(out_dir / "report.txt"),
            "gradcam_overlay": gradcam_path,
            "segmentation_overlay": seg_overlay_path,
            "segmentation_mask": seg_mask_path,
            "dir": str(out_dir),
        },
        "hybrid": {"config": str(hybrid_path)},
    }
    (out_dir / "summary.json").write_text(__import__("json").dumps(summary, indent=2), encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

