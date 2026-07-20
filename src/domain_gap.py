"""
Danh gia domain gap: PlantVillage (anh lab) -> PlantDoc (anh thuc dia).

Vi PlantDoc (27 lop/17 benh/13 loai) va PlantVillage (38 lop/26 benh/14 loai) KHONG
co cung tap nhan, buoc dau tien la lap BANG ANH XA LOP (class mapping) giua 2 bo du
lieu, chi giu lai cac lop giao nhau. Domain gap sau do CHI duoc danh gia tren tap lop
giao nhau nay - khong phai toan bo 38 lop cua PlantVillage.

Vi du bang anh xa lop (class_mapping_pv_pd.csv) co dinh dang:
    plantvillage_class,plantdoc_class
    Tomato___Early_blight,Tomato Early blight leaf
    Tomato___healthy,Tomato leaf
    ...
Can duoc chuan bi thu cong / ban-thu-cong (dua vao ten lop cua 2 bo du lieu) va luu
truoc khi chay script nay.

Vi du chay:
    python -m src.domain_gap --config configs/config.yaml --model resnet50
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.utils import load_config, get_device, get_logger
from src.datasets import build_index, LeafDataset, get_transforms
from src.models import build_model
from src.evaluate import run_inference, compute_metrics, plot_confusion_matrix, save_metrics


def load_class_mapping(mapping_csv: str) -> pd.DataFrame:
    if not Path(mapping_csv).exists():
        raise FileNotFoundError(
            f"Khong tim thay bang anh xa lop tai {mapping_csv}.\n"
            "Hay tao file CSV voi 2 cot: plantvillage_class, plantdoc_class "
            "(chi liet ke cac lop co tuong ung o ca 2 bo du lieu)."
        )
    return pd.read_csv(mapping_csv)


def build_plantdoc_eval_df(plantdoc_root: str, mapping_df: pd.DataFrame) -> pd.DataFrame:
    """
    Quet thu muc PlantDoc, chi giu lai cac anh thuoc lop co trong bang anh xa,
    va gan nhan theo class_name CUA PLANTVILLAGE (de dung chung class_to_idx voi
    mo hinh da huan luyen tren PlantVillage).
    """
    df = build_index(plantdoc_root, group_regex=r'^(?P<base_id>.+)\.(jpg|jpeg|png|JPG|JPEG|PNG)$')

    pd_to_pv = dict(zip(mapping_df["plantdoc_class"], mapping_df["plantvillage_class"]))
    df = df[df["class_name"].isin(pd_to_pv.keys())].copy()
    df["class_name"] = df["class_name"].map(pd_to_pv)

    if len(df) == 0:
        raise RuntimeError(
            "Khong co anh PlantDoc nao khop voi bang anh xa lop. "
            "Kiem tra lai ten thu muc lop trong PlantDoc va file mapping."
        )
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model", type=str, required=True,
                         choices=["cnn_baseline", "resnet50", "efficientnet_b0", "vit_b16"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    logger = get_logger(f"domain_gap.{args.model}")
    paths = cfg["paths"]

    ckpt_path = Path(paths["checkpoints_dir"]) / args.model / "best.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)
    class_to_idx = checkpoint["class_to_idx"]
    class_names_full = list(class_to_idx.keys())

    model = build_model(args.model, num_classes=len(class_names_full),
                         pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mapping_df = load_class_mapping(paths["class_mapping_csv"])
    logger.info(f"Bang anh xa lop: {len(mapping_df)} lop giao nhau giua PlantVillage & PlantDoc.")

    pd_eval_df = build_plantdoc_eval_df(paths["plantdoc_root"], mapping_df)
    logger.info(f"So anh PlantDoc dung de danh gia domain gap: {len(pd_eval_df)}")

    # Chi giu lai cac lop giao nhau khi tinh metric (bo qua cac lop PlantVillage
    # khong xuat hien trong PlantDoc de khong lam sai lech ket qua)
    intersect_classes = sorted(mapping_df["plantvillage_class"].unique())
    intersect_idx = {c: class_to_idx[c] for c in intersect_classes if c in class_to_idx}

    transform = get_transforms(cfg["data"]["image_size"], "test")
    dataset = LeafDataset(pd_eval_df, class_to_idx, transform=transform)
    loader = DataLoader(dataset, batch_size=cfg["data"]["batch_size"], shuffle=False,
                         num_workers=cfg["data"]["num_workers"])

    y_true, y_pred, y_prob = run_inference(model, loader, device)

    # Loc chi giu cac mau co nhan thuoc tap giao nhau (an toan, vi da loc tu buoc build_plantdoc_eval_df)
    mask = pd.Series(y_true).isin(intersect_idx.values()).values
    y_true_f, y_pred_f = y_true[mask], y_pred[mask]

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    used_class_names = [idx_to_class[i] for i in sorted(set(y_true_f) | set(y_pred_f))]

    metrics = compute_metrics(y_true_f, y_pred_f, used_class_names)

    results_dir = Path(paths["results_dir"]) / args.model / "domain_gap"
    results_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, str(results_dir / "metrics_plantdoc.json"))
    plot_confusion_matrix(y_true_f, y_pred_f, used_class_names,
                           str(results_dir / "confusion_matrix_plantdoc.png"))

    # So sanh voi ket qua tren tap lab (test PlantVillage) da luu truoc do
    lab_metrics_path = Path(paths["results_dir"]) / args.model / "metrics.json"
    if lab_metrics_path.exists():
        import json
        with open(lab_metrics_path, "r", encoding="utf-8") as f:
            lab_metrics = json.load(f)
        gap = lab_metrics["accuracy"] - metrics["accuracy"]
        logger.info(f"Accuracy tap lab (PlantVillage test) : {lab_metrics['accuracy']:.4f}")
        logger.info(f"Accuracy tap thuc dia (PlantDoc)      : {metrics['accuracy']:.4f}")
        logger.info(f"Domain gap (lab - thuc dia)           : {gap:.4f}")
        with open(results_dir / "domain_gap_summary.json", "w", encoding="utf-8") as f:
            json.dump({
                "lab_accuracy": lab_metrics["accuracy"],
                "plantdoc_accuracy": metrics["accuracy"],
                "gap": gap,
                "num_intersect_classes": len(intersect_classes),
            }, f, ensure_ascii=False, indent=2)
    else:
        logger.warning("Chua co metrics.json tren tap lab - hay chay src/train.py truoc.")

    logger.info(f"Hoan tat danh gia domain gap. Ket qua luu tai: {results_dir}")


if __name__ == "__main__":
    main()
