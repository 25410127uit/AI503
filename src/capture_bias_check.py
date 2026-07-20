"""
Tam soat rui ro "capture bias" cua PlantVillage da duoc ghi nhan trong tai lieu doc
lap: mot Random Forest huan luyen tren NHIEU NGAU NHIEN THUAN (khong phai dac trung
anh that) van dat ~49% accuracy tren tap test PlantVillage, cho thay nen/dieu kien
chup co tuong quan he thong voi nhan lop.

Script nay thuc hien 2 kiem tra doi chieu:
  1. random_noise_baseline(): tai lap thu nghiem - huan luyen Random Forest tren
     dac trung thong ke don gian cua NHIEU NGAU NHIEN co cung kich thuoc anh, xem
     accuracy co cao bat thuong khong (neu co obviously > 1/num_classes rat nhieu,
     kem theo nghi ngo pipeline/nhan bi loi ro ri, khong phai do capture bias that).
     Muc dich chinh la lam baseline tham chieu, khong phai ket luan cuoi cung.
  2. background_vs_leaf_focus(): dung mask phan tach la/nen don gian (dua tren
     nguong mau xanh la - HSV threshold) de kiem tra ty le nang luong Grad-CAM
     roi vao vung la so voi vung nen. Ty le thap bat thuong o nhieu anh la dau
     hieu mo hinh dang "hoc nen" thay vi hoc dac trung benh ly.

Vi du chay:
    python -m src.capture_bias_check --config configs/config.yaml --model resnet50
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.utils import load_config, get_device, get_logger
from src.models import build_model, is_transformer, get_gradcam_target_layer


def random_noise_baseline(num_classes: int, num_samples_per_class: int = 60,
                           image_size: int = 64, seed: int = 42) -> float:
    """
    Huan luyen RandomForest tren dac trung thong ke (mean/std moi kenh mau) cua anh
    NHIEU NGAU NHIEN THUAN duoc gan nhan gia lap ngau nhien (khong lien quan gi den
    noi dung anh). Day la doi chung: neu ban than pipeline khong co loi ro ri, accuracy
    ky vong ~ 1/num_classes. Dung de so sanh voi con so ~49% da duoc bao cao tren
    PlantVillage that (chay tren du lieu that, khong phai noise, trong notebook rieng)
    de minh hoa muc do "bat thuong" cua ket qua tren du lieu that.
    """
    rng = np.random.RandomState(seed)
    total = num_classes * num_samples_per_class

    noise_images = rng.rand(total, image_size, image_size, 3).astype(np.float32)
    labels = np.repeat(np.arange(num_classes), num_samples_per_class)

    features = noise_images.reshape(total, -1, 3).mean(axis=1)
    features = np.concatenate([features, noise_images.reshape(total, -1, 3).std(axis=1)], axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.3, random_state=seed, stratify=labels
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=seed)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    return acc


def segment_leaf_mask(image_rgb: np.ndarray) -> np.ndarray:
    """
    Phan tach la (mau xanh la / vang / nau benh) khoi nen bang nguong HSV don gian.
    Day KHONG phai segmentation chinh xac, chi du de uoc luong tho ty le vung la
    trong Grad-CAM heatmap.
    """
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    # Nguong rong: xanh la, vang, nau (cac mau thuong gap tren la kem ca vung benh)
    lower = np.array([15, 30, 30])
    upper = np.array([100, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return (mask > 0).astype(np.float32)


def background_vs_leaf_focus(gradcam_heatmap: np.ndarray, image_rgb: np.ndarray) -> dict:
    """
    Tra ve ty le nang luong Grad-CAM roi vao vung la (leaf_ratio) va vung nen
    (background_ratio). gradcam_heatmap: giá tri [0,1], cung kich thuoc voi image_rgb.
    """
    leaf_mask = segment_leaf_mask(image_rgb)
    bg_mask = 1.0 - leaf_mask

    total_energy = gradcam_heatmap.sum() + 1e-8
    leaf_energy = (gradcam_heatmap * leaf_mask).sum()
    bg_energy = (gradcam_heatmap * bg_mask).sum()

    return {
        "leaf_ratio": float(leaf_energy / total_energy),
        "background_ratio": float(bg_energy / total_energy),
        "leaf_area_fraction": float(leaf_mask.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model", type=str, default="resnet50",
                         choices=["cnn_baseline", "resnet50", "efficientnet_b0"],
                         help="Chi ap dung cho mo hinh dang CNN (co Grad-CAM)")
    parser.add_argument("--n-samples", type=int, default=200)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    logger = get_logger("capture_bias_check")
    paths = cfg["paths"]

    splits_csv = paths["splits_dir"] + "/plantvillage_splits.csv"
    df = pd.read_csv(splits_csv)
    num_classes = df["class_name"].nunique()

    # --- 1. Random noise baseline ---
    noise_acc = random_noise_baseline(num_classes=num_classes, seed=cfg["seed"])
    logger.info(f"[Doi chung] Random Forest tren nhieu ngau nhien: accuracy = {noise_acc:.4f} "
                f"(so sanh voi 1/num_classes = {1 / num_classes:.4f} va con so ~0.49 "
                f"da duoc bao cao trong tai lieu doc lap tren du lieu PlantVillage that)")

    # --- 2. Grad-CAM background vs leaf focus ---
    from src.explain.gradcam import compute_gradcam

    ckpt_path = Path(paths["checkpoints_dir"]) / args.model / "best.pt"
    if not ckpt_path.exists():
        logger.warning(f"Chua co checkpoint cho {args.model}, bo qua kiem tra Grad-CAM.")
        return

    checkpoint = torch.load(ckpt_path, map_location=device)
    class_to_idx = checkpoint["class_to_idx"]
    model = build_model(args.model, num_classes=len(class_to_idx), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    target_layer = get_gradcam_target_layer(model, args.model)

    test_df = df[df["split"] == "test"]
    sample_df = test_df.sample(n=min(args.n_samples, len(test_df)), random_state=cfg["seed"])

    leaf_ratios = []
    for _, row in sample_df.iterrows():
        image_bgr = cv2.imread(row["filepath"])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb_resized = cv2.resize(image_rgb, (cfg["data"]["image_size"],) * 2)

        heatmap, _ = compute_gradcam(model, target_layer, image_rgb_resized, device,
                                      target_class=class_to_idx[row["class_name"]])
        focus = background_vs_leaf_focus(heatmap, image_rgb_resized)
        leaf_ratios.append(focus["leaf_ratio"])

    leaf_ratios = np.array(leaf_ratios)
    logger.info(
        f"[Grad-CAM vs vung la] Trung binh ty le nang luong Grad-CAM roi vao la: "
        f"{leaf_ratios.mean():.3f} (std={leaf_ratios.std():.3f}) tren {len(leaf_ratios)} anh."
    )
    logger.info(
        "Neu ty le nay THAP (mo hinh tap trung nhieu vao nen thay vi la), day la dau hieu "
        "canh bao rang mo hinh co the dang loi dung capture bias (nen/anh sang) thay vi "
        "dac trung benh ly thuc su - can bao cao ro trong phan han che cua khoa luan."
    )

    out_path = Path(paths["results_dir"]) / args.model / "capture_bias_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "random_noise_rf_accuracy": float(noise_acc),
            "chance_level": 1 / num_classes,
            "gradcam_leaf_ratio_mean": float(leaf_ratios.mean()),
            "gradcam_leaf_ratio_std": float(leaf_ratios.std()),
            "n_samples": len(leaf_ratios),
        }, f, ensure_ascii=False, indent=2)
    logger.info(f"Ket qua luu tai: {out_path}")


if __name__ == "__main__":
    main()
