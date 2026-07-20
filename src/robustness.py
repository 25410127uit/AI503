"""
Kiem tra do ben vung (robustness) cua mo hinh duoi cac dieu kien chup anh khong ly
tuong: mo (blur), nhieu (noise), thieu/du sang (brightness), la chong lan (occlusion).

Vi du chay:
    python -m src.robustness --config configs/config.yaml --model resnet50
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.utils import load_config, get_device, get_logger
from src.models import build_model
from src.evaluate import run_inference, compute_metrics


def apply_corruption(image: np.ndarray, corruption: str, severity: int) -> np.ndarray:
    """image: HWC, RGB, uint8. severity trong {1,2,3} (nhe -> nang)."""
    if corruption == "gaussian_blur":
        ksize = [3, 7, 11][severity - 1]
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    if corruption == "gaussian_noise":
        sigma = [10, 25, 45][severity - 1]
        noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    if corruption == "brightness_down":
        factor = [0.8, 0.55, 0.3][severity - 1]
        return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    if corruption == "brightness_up":
        factor = [1.2, 1.5, 1.8][severity - 1]
        return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    if corruption == "occlusion":
        # Mo phong la chong lan: ve cac hinh chu nhat den ngau nhien len anh
        n_patches = [1, 3, 6][severity - 1]
        h, w = image.shape[:2]
        out = image.copy()
        for _ in range(n_patches):
            ph, pw = h // 6, w // 6
            y0 = np.random.randint(0, max(h - ph, 1))
            x0 = np.random.randint(0, max(w - pw, 1))
            out[y0:y0 + ph, x0:x0 + pw] = 0
        return out

    raise ValueError(f"Unknown corruption: {corruption}")


class CorruptedDataset(Dataset):
    """Boc mot LeafDataset-style DataFrame, ap dung corruption truoc khi normalize."""

    def __init__(self, df: pd.DataFrame, class_to_idx: dict, image_size: int,
                 corruption: str, severity: int):
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.image_size = image_size
        self.corruption = corruption
        self.severity = severity
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["filepath"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))

        if self.corruption != "none":
            image = apply_corruption(image, self.corruption, self.severity)

        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()

        label = self.class_to_idx[row["class_name"]]
        return image, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model", type=str, required=True,
                         choices=["cnn_baseline", "resnet50", "efficientnet_b0", "vit_b16"])
    parser.add_argument("--n-samples", type=int, default=1000,
                         help="So mau lay tu tap test de kiem tra (de tang toc do)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    logger = get_logger(f"robustness.{args.model}")
    paths = cfg["paths"]

    ckpt_path = Path(paths["checkpoints_dir"]) / args.model / "best.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)
    class_to_idx = checkpoint["class_to_idx"]

    model = build_model(args.model, num_classes=len(class_to_idx), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    splits_csv = paths["splits_dir"] + "/plantvillage_splits.csv"
    df = pd.read_csv(splits_csv)
    test_df = df[df["split"] == "test"]
    if len(test_df) > args.n_samples:
        test_df = test_df.sample(n=args.n_samples, random_state=cfg["seed"])

    image_size = cfg["data"]["image_size"]
    results = []

    # Baseline (khong corruption)
    clean_ds = CorruptedDataset(test_df, class_to_idx, image_size, "none", 0)
    clean_loader = DataLoader(clean_ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
                               num_workers=cfg["data"]["num_workers"])
    y_true, y_pred, _ = run_inference(model, clean_loader, device)
    clean_metrics = compute_metrics(y_true, y_pred, list(class_to_idx.keys()))
    results.append({"corruption": "none", "severity": 0, "accuracy": clean_metrics["accuracy"],
                     "f1_macro": clean_metrics["f1_macro"]})
    logger.info(f"[clean] accuracy={clean_metrics['accuracy']:.4f}")

    for corruption in cfg["robustness"]["corruptions"]:
        for severity in cfg["robustness"]["severities"]:
            ds = CorruptedDataset(test_df, class_to_idx, image_size, corruption, severity)
            loader = DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
                                 num_workers=cfg["data"]["num_workers"])
            y_true, y_pred, _ = run_inference(model, loader, device)
            m = compute_metrics(y_true, y_pred, list(class_to_idx.keys()))
            results.append({"corruption": corruption, "severity": severity,
                             "accuracy": m["accuracy"], "f1_macro": m["f1_macro"]})
            logger.info(f"[{corruption} severity={severity}] accuracy={m['accuracy']:.4f} "
                        f"(delta so voi clean: {m['accuracy'] - clean_metrics['accuracy']:+.4f})")

    results_dir = Path(paths["results_dir"]) / args.model / "robustness"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(results)
    out_df.to_csv(results_dir / "robustness_results.csv", index=False)
    logger.info(f"Hoan tat. Ket qua luu tai: {results_dir / 'robustness_results.csv'}")


if __name__ == "__main__":
    main()
