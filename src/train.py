"""
Script huan luyen chinh - dung chung cho ca 4 kien truc mo hinh.

Vi du chay:
    python -m src.train --config configs/config.yaml --model resnet50
    python -m src.train --config configs/config.yaml --model vit_b16 --epochs 15

Sau khi chay xong:
    checkpoints/<model_name>/best.pt        - trong so mo hinh tot nhat (theo val F1-macro)
    results/<model_name>/metrics.json       - metrics tren tap test (lab, PlantVillage)
    results/<model_name>/confusion_matrix.png
    results/<model_name>/history.csv        - lich su loss/accuracy qua cac epoch
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils import set_seed, load_config, get_device, get_logger, AverageMeter, save_checkpoint, save_resolved_config
from src.datasets import (
    prepare_and_save_splits, build_class_to_idx, LeafDataset, get_transforms,
)
from src.losses import FocalLoss, class_weights_from_counts
from src.models import build_model
from src.evaluate import run_inference, compute_metrics, plot_confusion_matrix, save_metrics


def build_dataloaders(cfg: dict, df: pd.DataFrame, class_to_idx: dict):
    data_cfg = cfg["data"]
    aug_cfg = cfg["augmentation"]

    loaders = {}
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split]
        transform = get_transforms(data_cfg["image_size"], split, aug_cfg)
        dataset = LeafDataset(split_df, class_to_idx, transform=transform)
        loaders[split] = DataLoader(
            dataset,
            batch_size=data_cfg["batch_size"],
            shuffle=(split == "train"),
            num_workers=data_cfg["num_workers"],
            pin_memory=True,
            drop_last=(split == "train"),
        )
        if split == "train":
            train_dataset = dataset
    return loaders, train_dataset


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp: bool):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()

        loss_meter.update(loss.item(), n=images.size(0))
        acc_meter.update(acc, n=images.size(0))

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def validate(model, loader, criterion, device, class_names):
    y_true, y_pred, y_prob = run_inference(model, loader, device)
    logits_loss = None  # loss tinh rieng ben duoi de nhat quan voi criterion

    # Tinh lai loss trung binh tren tap val (mot pass rieng vi run_inference
    # chi tra ve prob/pred, khong tra ve loss)
    model.eval()
    loss_meter = AverageMeter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        loss_meter.update(loss.item(), n=images.size(0))

    metrics = compute_metrics(y_true, y_pred, class_names)
    metrics["loss"] = loss_meter.avg
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model", type=str, required=True,
                         choices=["cnn_baseline", "resnet50", "efficientnet_b0", "vit_b16"])
    parser.add_argument("--epochs", type=int, default=None, help="Ghi de so epoch trong config")
    parser.add_argument("--rebuild-splits", action="store_true",
                         help="Quet lai thu muc du lieu va tao lai file split CSV")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    logger = get_logger(f"train.{args.model}",
                         log_file=f"{cfg['paths']['results_dir']}/{args.model}/train.log")
    logger.info(f"Device: {device} | Model: {args.model}")

    paths = cfg["paths"]
    splits_csv = paths["splits_dir"] + "/plantvillage_splits.csv"

    if args.rebuild_splits or not Path(splits_csv).exists():
        df = prepare_and_save_splits(
            root_dir=paths["plantvillage_root"],
            group_regex=cfg["data"]["group_regex"],
            out_csv=splits_csv,
            val_ratio=cfg["data"]["val_ratio"],
            test_ratio=cfg["data"]["test_ratio"],
            seed=cfg["seed"],
        )
    else:
        df = pd.read_csv(splits_csv)
        logger.info(f"Da tai split co san tu {splits_csv}")

    class_to_idx = build_class_to_idx(df)
    class_names = list(class_to_idx.keys())
    num_classes = len(class_names)
    logger.info(f"So luong lop: {num_classes}")

    loaders, train_dataset = build_dataloaders(cfg, df, class_to_idx)

    # --- Xu ly mat can bang lop ---
    class_counts = torch.tensor(train_dataset.get_class_counts())
    train_cfg = cfg["training"]
    if train_cfg["use_focal_loss"]:
        alpha = class_weights_from_counts(class_counts, mode="inverse_sqrt")
        criterion = FocalLoss(gamma=train_cfg["focal_gamma"], alpha=alpha,
                               label_smoothing=train_cfg["label_smoothing"])
        logger.info("Su dung Focal Loss voi class-weighted alpha (inverse_sqrt).")
    else:
        weights = class_weights_from_counts(class_counts, mode="inverse").to(device)
        criterion = nn.CrossEntropyLoss(weight=weights,
                                         label_smoothing=train_cfg["label_smoothing"])
        logger.info("Su dung CrossEntropyLoss voi class weighting.")

    # --- Model ---
    model_spec = next(m for m in cfg["models"] if m["type"] == args.model)
    model = build_model(args.model, num_classes=num_classes,
                         pretrained=model_spec["pretrained"]).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                   weight_decay=train_cfg["weight_decay"])
    epochs = args.epochs or train_cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=train_cfg["amp"] and device.type == "cuda")

    ckpt_dir = Path(paths["checkpoints_dir"]) / args.model
    results_dir = Path(paths["results_dir"]) / args.model
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Luu lai config da resolve (bao gom --epochs override neu co) de tai lap sau nay
    resolved_cfg = dict(cfg)
    resolved_cfg["_resolved_overrides"] = {"epochs_arg": args.epochs, "model": args.model}
    save_resolved_config(resolved_cfg, str(results_dir / "config_used.yaml"))

    best_f1 = -1.0
    patience_counter = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device,
            use_amp=train_cfg["amp"] and device.type == "cuda",
        )
        val_metrics = validate(model, loaders["val"], criterion, device, class_names)
        scheduler.step()

        logger.info(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1_macro={val_metrics['f1_macro']:.4f}"
        )

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_metrics["loss"], "val_acc": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
        })

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            patience_counter = 0
            save_checkpoint({
                "model_state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "model_type": args.model,
                "epoch": epoch,
                "val_f1_macro": best_f1,
            }, str(ckpt_dir / "best.pt"))
            logger.info(f"  -> Luu checkpoint tot nhat (val_f1_macro={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= train_cfg["early_stopping_patience"]:
                logger.info(f"Early stopping tai epoch {epoch}.")
                break

    pd.DataFrame(history).to_csv(results_dir / "history.csv", index=False)

    # --- Danh gia tren tap test (lab) voi checkpoint tot nhat ---
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    y_true, y_pred, y_prob = run_inference(model, loaders["test"], device)
    test_metrics = compute_metrics(y_true, y_pred, class_names)
    save_metrics(test_metrics, str(results_dir / "metrics.json"))
    plot_confusion_matrix(y_true, y_pred, class_names, str(results_dir / "confusion_matrix.png"))

    logger.info(f"[TEST - PlantVillage] accuracy={test_metrics['accuracy']:.4f} "
                f"f1_macro={test_metrics['f1_macro']:.4f}")
    logger.info(f"Hoan tat. Ket qua luu tai: {results_dir}")


if __name__ == "__main__":
    main()
