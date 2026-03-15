from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

# Ensure project root is on PYTHONPATH when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset.segmentation_dataset import build_segmentation_samples, StrokeSegmentationDataset
from dataset.splits import group_split
from segmentation.attention_unet import AttentionUNet
from segmentation.losses import DiceBCELoss, dice_coef, iou_coef
from utils.io import load_yaml, make_project_paths, save_json
from utils.logging_utils import setup_logger
from utils.plots import plot_training_curves
from utils.seed import get_device, seed_everything
from utils.transforms import build_segmentation_transforms

def _run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer, device: torch.device, scaler: GradScaler):
    is_train = optimizer is not None
    model.train(is_train)
    losses, dices, ious = [], [], []
    amp_enabled = device.type == "cuda"
    for x, y, _ in tqdm(loader, desc="train" if is_train else "eval", leave=False):
        x = x.to(device, non_blocking=True)  # images
        y = y.to(device, non_blocking=True)  # masks
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp_enabled):
            logits = model(x)
            loss = criterion(logits, y)
        if is_train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        prob = torch.sigmoid(logits)
        losses.append(loss.item())
        dices.append(float(dice_coef((prob > 0.5).float(), y).item()))
        ious.append(float(iou_coef((prob > 0.5).float(), y).item()))
    return float(np.mean(losses)), float(np.mean(dices)), float(np.mean(ious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    paths = make_project_paths(Path(".").resolve(), cfg["project"]["output_dir"])
    run_name = f"seg_attention_unet_{time.strftime('%Y%m%d_%H%M%S')}"
    logger = setup_logger(run_name, paths.logs / f"{run_name}.log")

    seed_everything(int(cfg["project"]["seed"]))
    device = get_device(cfg["project"]["device"])
    print(f"Using device: {device}")
    logger.info(f"Device: {device}")

    dataset_root = (Path(".").resolve() / cfg["data"]["dataset_root"]).resolve()
    img_dirs = [cfg["data"]["segmentation_dirs"]["images_dir"], cfg["data"]["segmentation_dirs"]["images_dir_2"]]
    mask_dirs = [cfg["data"]["segmentation_dirs"]["masks_dir"], cfg["data"]["segmentation_dirs"]["masks_dir_2"]]
    samples = build_segmentation_samples(dataset_root, img_dirs, mask_dirs)
    logger.info(f"Total segmentation pairs: {len(samples)}")

    split = group_split(
        items=[Path(s.image_path) for s in samples],
        train=float(cfg["data"]["split"]["train"]),
        val=float(cfg["data"]["split"]["val"]),
        test=float(cfg["data"]["split"]["test"]),
        seed=int(cfg["project"]["seed"]),
        group_strategy=str(cfg["data"]["split"]["group_strategy"]),
        filename_prefix_digits=int(cfg["data"]["split"]["filename_prefix_digits"]),
    )

    in_size = int(cfg["segmentation"]["input_size"])
    tr_tf = build_segmentation_transforms(in_size, is_train=True)
    ev_tf = build_segmentation_transforms(in_size, is_train=False)
    ds_tr = StrokeSegmentationDataset(samples, transform=tr_tf)
    ds_ev = StrokeSegmentationDataset(samples, transform=ev_tf)

    train_loader = DataLoader(
        Subset(ds_tr, split.train_idx),
        batch_size=int(cfg["segmentation"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["segmentation"]["num_workers"]),
        pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(ds_ev, split.val_idx),
        batch_size=int(cfg["segmentation"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["segmentation"]["num_workers"]),
        pin_memory=True,
    )
    test_loader = DataLoader(
        Subset(ds_ev, split.test_idx),
        batch_size=int(cfg["segmentation"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["segmentation"]["num_workers"]),
        pin_memory=True,
    )

    model = AttentionUNet(in_channels=3, out_channels=1, base=32).to(device)
    criterion = DiceBCELoss(dice_weight=0.6)
    optim = torch.optim.AdamW(model.parameters(), lr=float(cfg["segmentation"]["lr"]), weight_decay=float(cfg["segmentation"]["weight_decay"]))
    scaler = GradScaler(enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "train_dice": [], "val_dice": [], "train_iou": [], "val_iou": []}
    best_val_dice = -1.0
    best_ckpt = paths.checkpoints / f"{run_name}_best.pt"

    for epoch in range(int(cfg["segmentation"]["epochs"])):
        logger.info(f"Epoch {epoch+1}/{int(cfg['segmentation']['epochs'])}")
        tr_loss, tr_d, tr_i = _run_epoch(model, train_loader, criterion, optim, device, scaler)
        va_loss, va_d, va_i = _run_epoch(model, val_loader, criterion, None, device, scaler)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_dice"].append(tr_d)
        history["val_dice"].append(va_d)
        history["train_iou"].append(tr_i)
        history["val_iou"].append(va_i)
        logger.info(f"train loss={tr_loss:.4f} dice={tr_d:.4f} iou={tr_i:.4f} | val loss={va_loss:.4f} dice={va_d:.4f} iou={va_i:.4f}")
        if device.type == "cuda":
            logger.info(
                f"GPU memory | allocated={torch.cuda.memory_allocated() / (1024**2):.1f}MB "
                f"reserved={torch.cuda.memory_reserved() / (1024**2):.1f}MB"
            )
        if va_d > best_val_dice:
            best_val_dice = va_d
            torch.save({"model_state": model.state_dict(), "input_size": in_size}, best_ckpt)
            logger.info(f"Saved best checkpoint: {best_ckpt}")

    plot_training_curves(history, paths.plots / f"{run_name}_curves.png", title="Attention U-Net loss/dice/iou")

    # test eval
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    te_loss, te_d, te_i = _run_epoch(model, test_loader, criterion, None, device, scaler)

    metrics_out = {
        "run_name": run_name,
        "best_val_dice": best_val_dice,
        "test": {"loss": te_loss, "dice": te_d, "iou": te_i},
        "checkpoint": str(best_ckpt),
        "history": history,
    }
    save_json(paths.metrics / f"{run_name}_metrics.json", metrics_out)
    logger.info(f"Saved metrics JSON: {paths.metrics / f'{run_name}_metrics.json'}")


if __name__ == "__main__":
    main()

