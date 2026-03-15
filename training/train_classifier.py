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

from dataset.classification_dataset import build_classification_samples, StrokeClassificationDataset
from dataset.label_mapping import ENGLISH_CLASS_ORDER
from dataset.splits import group_split
from evaluation.metrics import compute_classification_metrics, compute_roc_curves_ovr
from models.classifiers import create_timm_classifier, freeze_backbone, unfreeze_all
from utils.io import load_yaml, make_project_paths, save_json
from utils.logging_utils import setup_logger
from utils.plots import plot_confusion_matrix, plot_roc_curves, plot_training_curves
from utils.seed import get_device, seed_everything
from utils.transforms import build_classification_transforms

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: GradScaler,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    losses = []
    correct = 0
    total = 0
    amp_enabled = device.type == "cuda"
    for x, y, _ in tqdm(loader, desc="train" if is_train else "eval", leave=False):
        x = x.to(device, non_blocking=True)  # images
        y = y.to(device, non_blocking=True)  # labels
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp_enabled):
            logits = model(x)
            loss = criterion(logits, y)
        if is_train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        losses.append(loss.item())
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return float(np.mean(losses)), float(correct / max(1, total))


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred, y_proba = [], [], []
    amp_enabled = device.type == "cuda"
    for x, y, _ in tqdm(loader, desc="predict", leave=False):
        x = x.to(device, non_blocking=True)
        with autocast(enabled=amp_enabled):
            logits = model(x)
            proba = torch.softmax(logits, dim=1)
        y_true.append(y.numpy())
        y_pred.append(torch.argmax(proba, dim=1).cpu().numpy())
        y_proba.append(proba.cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_proba)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model", required=True, choices=["efficientnet_b4", "resnet50", "swin"])
    ap.add_argument("--num_workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    paths = make_project_paths(Path(".").resolve(), cfg["project"]["output_dir"])
    run_name = f"clf_{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"
    logger = setup_logger(run_name, paths.logs / f"{run_name}.log")

    seed_everything(int(cfg["project"]["seed"]))
    device = get_device(cfg["project"]["device"])
    print(f"Using device: {device}")
    logger.info(f"Device: {device}")

    dataset_root = (Path(".").resolve() / cfg["data"]["dataset_root"]).resolve()
    samples = build_classification_samples(dataset_root, cfg["data"]["class_dirs"])
    logger.info(f"Total classification samples: {len(samples)}")

    # split (leakage-safe best-effort)
    split = group_split(
        items=[Path(s.path) for s in samples],
        train=float(cfg["data"]["split"]["train"]),
        val=float(cfg["data"]["split"]["val"]),
        test=float(cfg["data"]["split"]["test"]),
        seed=int(cfg["project"]["seed"]),
        group_strategy=str(cfg["data"]["split"]["group_strategy"]),
        filename_prefix_digits=int(cfg["data"]["split"]["filename_prefix_digits"]),
    )

    spec = cfg["models"][args.model]
    input_size = int(spec["input_size"])
    train_tf = build_classification_transforms(
        input_size=input_size,
        is_train=True,
        rotate_limit=int(cfg["augmentation"]["rotate_limit"]),
        hflip_p=float(cfg["augmentation"]["hflip_p"]),
        contrast_limit=float(cfg["augmentation"]["contrast_limit"]),
        gauss_noise_var_limit=tuple(cfg["augmentation"]["gauss_noise_var_limit"]),
    )
    eval_tf = build_classification_transforms(
        input_size=input_size,
        is_train=False,
        rotate_limit=int(cfg["augmentation"]["rotate_limit"]),
        hflip_p=float(cfg["augmentation"]["hflip_p"]),
        contrast_limit=float(cfg["augmentation"]["contrast_limit"]),
        gauss_noise_var_limit=tuple(cfg["augmentation"]["gauss_noise_var_limit"]),
    )

    ds_train = StrokeClassificationDataset(samples, transform=train_tf)
    ds_eval = StrokeClassificationDataset(samples, transform=eval_tf)

    train_loader = DataLoader(
        Subset(ds_train, split.train_idx),
        batch_size=int(cfg["classification"]["batch_size"]),
        shuffle=True,
        num_workers=int(args.num_workers or cfg["classification"]["num_workers"]),
        pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(ds_eval, split.val_idx),
        batch_size=int(cfg["classification"]["batch_size"]),
        shuffle=False,
        num_workers=int(args.num_workers or cfg["classification"]["num_workers"]),
        pin_memory=True,
    )
    test_loader = DataLoader(
        Subset(ds_eval, split.test_idx),
        batch_size=int(cfg["classification"]["batch_size"]),
        shuffle=False,
        num_workers=int(args.num_workers or cfg["classification"]["num_workers"]),
        pin_memory=True,
    )

    model = create_timm_classifier(spec["name"], num_classes=int(cfg["classification"]["num_classes"]), pretrained=True)
    model = model.to(device)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # Stage 1: frozen backbone
    freeze_backbone(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg["classification"]["label_smoothing"]))
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["classification"]["lr_frozen"]),
        weight_decay=float(cfg["classification"]["weight_decay"]),
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val = -1.0
    best_ckpt = paths.checkpoints / f"{run_name}_best.pt"

    total_epochs = int(cfg["classification"]["epochs_frozen"]) + int(cfg["classification"]["epochs_finetune"])
    for epoch in range(total_epochs):
        if epoch == int(cfg["classification"]["epochs_frozen"]):
            logger.info("Unfreezing all layers for fine-tuning.")
            unfreeze_all(model)
            optim = torch.optim.AdamW(
                model.parameters(),
                lr=float(cfg["classification"]["lr_finetune"]),
                weight_decay=float(cfg["classification"]["weight_decay"]),
            )

        logger.info(f"Epoch {epoch+1}/{total_epochs}")
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, optim, device, scaler)
        va_loss, va_acc = _run_epoch(model, val_loader, criterion, None, device, scaler)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        logger.info(f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | val loss={va_loss:.4f} acc={va_acc:.4f}")
        if device.type == "cuda":
            logger.info(
                f"GPU memory | allocated={torch.cuda.memory_allocated() / (1024**2):.1f}MB "
                f"reserved={torch.cuda.memory_reserved() / (1024**2):.1f}MB"
            )

        if va_acc > best_val:
            best_val = va_acc
            torch.save({"model_state": model.state_dict(), "spec": spec, "class_names": ENGLISH_CLASS_ORDER}, best_ckpt)
            logger.info(f"Saved best checkpoint: {best_ckpt}")

    # plots
    plot_training_curves(history, paths.plots / f"{run_name}_curves.png", title=f"{args.model} loss/acc")

    # evaluation on val + test using best ckpt
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    y_true_val, y_pred_val, y_proba_val = _predict(model, val_loader, device)
    val_metrics = compute_classification_metrics(y_true_val, y_pred_val, y_proba_val, num_classes=len(ENGLISH_CLASS_ORDER))
    roc_val = compute_roc_curves_ovr(y_true_val, y_proba_val, ENGLISH_CLASS_ORDER)
    plot_confusion_matrix(val_metrics.confusion_matrix, ENGLISH_CLASS_ORDER, paths.plots / f"{run_name}_cm_val.png", title=f"{args.model} val CM")
    plot_roc_curves(roc_val, paths.plots / f"{run_name}_roc_val.png", title=f"{args.model} val ROC")

    y_true_te, y_pred_te, y_proba_te = _predict(model, test_loader, device)
    test_metrics = compute_classification_metrics(y_true_te, y_pred_te, y_proba_te, num_classes=len(ENGLISH_CLASS_ORDER))
    roc_te = compute_roc_curves_ovr(y_true_te, y_proba_te, ENGLISH_CLASS_ORDER)
    plot_confusion_matrix(test_metrics.confusion_matrix, ENGLISH_CLASS_ORDER, paths.plots / f"{run_name}_cm_test.png", title=f"{args.model} test CM")
    plot_roc_curves(roc_te, paths.plots / f"{run_name}_roc_test.png", title=f"{args.model} test ROC")

    metrics_out = {
        "run_name": run_name,
        "model_key": args.model,
        "model_name": spec["name"],
        "input_size": input_size,
        "best_val_acc": best_val,
        "val": {
            "accuracy": val_metrics.accuracy,
            "precision_macro": val_metrics.precision_macro,
            "recall_macro": val_metrics.recall_macro,
            "f1_macro": val_metrics.f1_macro,
            "roc_auc_ovr": val_metrics.roc_auc_ovr,
        },
        "test": {
            "accuracy": test_metrics.accuracy,
            "precision_macro": test_metrics.precision_macro,
            "recall_macro": test_metrics.recall_macro,
            "f1_macro": test_metrics.f1_macro,
            "roc_auc_ovr": test_metrics.roc_auc_ovr,
        },
        "checkpoint": str(best_ckpt),
        "history": history,
    }
    save_json(paths.metrics / f"{run_name}_metrics.json", metrics_out)
    logger.info(f"Saved metrics JSON: {paths.metrics / f'{run_name}_metrics.json'}")


if __name__ == "__main__":
    main()

