"""
SHAP (SHapley Additive exPlanations) - hang muc MO RONG, chi thuc hien neu con
thoi gian (chi phi tinh toan cao, dac biet ket hop voi ViT). Uu tien dung cho mo
hinh baseline (CNN/ResNet) tren mot tap nho anh mau, KHONG chay tren toan bo test set.

Su dung shap.GradientExplainer (nhanh hon DeepExplainer cho model CNN lon) voi mot
tap "background" nho lam tham chieu.

Vi du chay:
    python -m src.explain.shap_explain --config configs/config.yaml --model resnet50
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.utils import load_config, get_device, get_logger
from src.models import build_model
from src.datasets import get_transforms

try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False


def load_image_batch(filepaths: list, image_size: int) -> torch.Tensor:
    import cv2
    transform = get_transforms(image_size, "test")
    tensors = []
    for fp in filepaths:
        img = cv2.imread(fp)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensors.append(transform(image=img)["image"])
    return torch.stack(tensors)


def run_shap_explanation(model, background_tensor: torch.Tensor, test_tensor: torch.Tensor,
                          device, class_names: list, out_dir: str):
    if not _HAS_SHAP:
        raise ImportError("Chua cai dat thu vien 'shap'. Chay: pip install shap")

    model.eval()
    background = background_tensor.to(device)
    test_images = test_tensor.to(device)

    explainer = shap.GradientExplainer(model, background)
    shap_values, indexes = explainer.shap_values(test_images, ranked_outputs=3, nsamples=50)

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # shap_values: list [num_ranked_outputs] cua array [N, C, H, W]
    index_names = np.vectorize(lambda i: class_names[i])(indexes.cpu().numpy())

    shap_numpy = [np.transpose(sv.cpu().numpy(), (0, 2, 3, 1)) for sv in shap_values]
    test_numpy = np.transpose(test_images.cpu().numpy(), (0, 2, 3, 1))

    shap.image_plot(shap_numpy, test_numpy, index_names, show=False)
    import matplotlib.pyplot as plt
    plt.savefig(str(Path(out_dir) / "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return shap_values, indexes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model", type=str, default="resnet50",
                         choices=["cnn_baseline", "resnet50", "efficientnet_b0"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    logger = get_logger(f"shap.{args.model}")
    paths = cfg["paths"]
    explain_cfg = cfg["explain"]

    if not explain_cfg.get("shap_enabled", False):
        logger.info("SHAP dang bi tat trong config (explain.shap_enabled: false). "
                     "Day la hang muc mo rong, chi bat neu con du thoi gian.")
        return

    ckpt_path = Path(paths["checkpoints_dir"]) / args.model / "best.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)
    class_to_idx = checkpoint["class_to_idx"]
    class_names = list(class_to_idx.keys())

    model = build_model(args.model, num_classes=len(class_names), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    splits_csv = paths["splits_dir"] + "/plantvillage_splits.csv"
    df = pd.read_csv(splits_csv)
    train_df = df[df["split"] == "train"].sample(
        n=explain_cfg["shap_background_samples"], random_state=cfg["seed"])
    test_df = df[df["split"] == "test"].sample(
        n=explain_cfg["shap_test_samples"], random_state=cfg["seed"])

    image_size = cfg["data"]["image_size"]
    background_tensor = load_image_batch(train_df["filepath"].tolist(), image_size)
    test_tensor = load_image_batch(test_df["filepath"].tolist(), image_size)

    out_dir = Path(paths["results_dir"]) / args.model / "shap"
    run_shap_explanation(model, background_tensor, test_tensor, device, class_names, str(out_dir))
    logger.info(f"Hoan tat SHAP. Ket qua luu tai: {out_dir}")


if __name__ == "__main__":
    main()
