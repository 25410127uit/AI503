"""
Ablation study: do luong dong gop cua tung thanh phan trong pipeline bang cach
tat/bat tung thanh phan va so sanh ket qua tren cung mot tap test.

Cac nhanh ablation mac dinh (co the tuy chinh qua --arms):
  - full                : cau hinh day du (augmentation + focal loss + pretrained)
  - no_augmentation      : tat augmentation manh (chi resize+normalize khi train)
  - no_focal_loss        : dung CrossEntropyLoss thuong (co class weight) thay vi Focal Loss
  - no_class_balancing   : khong xu ly mat can bang lop (CrossEntropyLoss khong weight,
                            khong focal loss) - de minh hoa tam quan trong cua buoc nay
  - no_pretrained        : huan luyen tu dau (khong dung trong so ImageNet) - chi co
                            y nghia voi resnet50/efficientnet_b0/vit_b16 (cnn_baseline
                            von di khong pretrained nen bo qua nhanh nay)

Vi du chay:
    python -m src.ablation --config configs/config.yaml --model resnet50 --epochs 10
    python -m src.ablation --config configs/config.yaml --model vit_b16 --epochs 8 \
        --arms full no_augmentation no_pretrained
"""
import argparse
import copy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from src.utils import set_seed, load_config, get_device, get_logger, save_checkpoint, save_resolved_config
from src.datasets import prepare_and_save_splits, build_class_to_idx
from src.losses import FocalLoss, class_weights_from_counts
from src.models import build_model
from src.evaluate import run_inference, compute_metrics, save_metrics
from src.train import build_dataloaders, train_one_epoch, validate

ARM_DEFINITIONS = {
    "full": {},
    "no_augmentation": {"disable_augmentation": True},
    "no_focal_loss": {"use_focal_loss": False, "use_class_weight": True},
    "no_class_balancing": {"use_focal_loss": False, "use_class_weight": False},
    "no_pretrained": {"pretrained": False},
}


def apply_arm_overrides(cfg: dict, arm_name: str) -> dict:
    """Tra ve mot ban sao config da duoc chinh sua theo cau hinh cua nhanh ablation."""
    cfg = copy.deepcopy(cfg)
    overrides = ARM_DEFINITIONS[arm_name]

    if overrides.get("disable_augmentation"):
        # Dat toan bo xac suat augmentation ve 0 -> get_transforms('train', ...) se
        # tuong duong chi resize + normalize (giong pipeline eval)
        for k in cfg["augmentation"]:
            cfg["augmentation"][k] = 0.0

    cfg["_ablation_use_focal_loss"] = overrides.get("use_focal_loss", cfg["training"]["use_focal_loss"])
    cfg["_ablation_use_class_weight"] = overrides.get("use_class_weight", True)
    cfg["_ablation_pretrained"] = overrides.get("pretrained", None)  # None = giu nguyen config goc

    return cfg


def run_single_arm(cfg: dict, model_type: str, arm_name: str, epochs: int,
                    df: pd.DataFrame, class_to_idx: dict, device, logger) -> dict:
    logger.info(f"===== Ablation arm: {arm_name} =====")
    arm_cfg = apply_arm_overrides(cfg, arm_name)
    class_names = list(class_to_idx.keys())

    # Luu lai config da resolve CUA RIENG nhanh nay - quan trong vi moi arm co config
    # khac nhau (augmentation/focal loss/pretrained bi override trong bo nho), neu
    # khong luu lai se khong the biet chinh xac cau hinh nao da tao ra ket qua nao.
    arm_results_dir = Path(cfg["paths"]["results_dir"]) / model_type / "ablation"
    save_resolved_config(
        {**arm_cfg, "_arm_name": arm_name, "_epochs": epochs},
        str(arm_results_dir / f"config_used__{arm_name}.yaml"),
    )

    loaders, train_dataset = build_dataloaders(arm_cfg, df, class_to_idx)

    class_counts = torch.tensor(train_dataset.get_class_counts())
    train_cfg = arm_cfg["training"]

    if arm_cfg["_ablation_use_focal_loss"]:
        alpha = class_weights_from_counts(class_counts, mode="inverse_sqrt")
        criterion = FocalLoss(gamma=train_cfg["focal_gamma"], alpha=alpha,
                               label_smoothing=train_cfg["label_smoothing"])
    elif arm_cfg["_ablation_use_class_weight"]:
        weights = class_weights_from_counts(class_counts, mode="inverse").to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=train_cfg["label_smoothing"])
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg["label_smoothing"])

    model_spec = next(m for m in arm_cfg["models"] if m["type"] == model_type)
    pretrained = arm_cfg["_ablation_pretrained"]
    if pretrained is None:
        pretrained = model_spec["pretrained"]

    model = build_model(model_type, num_classes=len(class_names), pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                   weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=train_cfg["amp"] and device.type == "cuda")

    best_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device,
            use_amp=train_cfg["amp"] and device.type == "cuda",
        )
        val_metrics = validate(model, loaders["val"], criterion, device, class_names)
        scheduler.step()

        logger.info(f"  [{arm_name}] epoch {epoch}/{epochs} "
                    f"train_loss={train_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
                    f"val_f1_macro={val_metrics['f1_macro']:.4f}")

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    y_true, y_pred, _ = run_inference(model, loaders["test"], device)
    test_metrics = compute_metrics(y_true, y_pred, class_names)
    test_metrics["arm"] = arm_name
    test_metrics["best_val_f1_macro"] = best_f1

    logger.info(f"  [{arm_name}] TEST accuracy={test_metrics['accuracy']:.4f} "
                f"f1_macro={test_metrics['f1_macro']:.4f}")
    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model", type=str, required=True,
                         choices=["cnn_baseline", "resnet50", "efficientnet_b0", "vit_b16"])
    parser.add_argument("--epochs", type=int, default=10,
                         help="So epoch cho MOI nhanh ablation (nen it hon epoch huan luyen "
                              "chinh thuc vi day chi la thi nghiem doi chieu tuong doi)")
    parser.add_argument("--arms", nargs="+", default=list(ARM_DEFINITIONS.keys()),
                         choices=list(ARM_DEFINITIONS.keys()),
                         help="Danh sach cac nhanh ablation can chay")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    logger = get_logger(f"ablation.{args.model}")
    paths = cfg["paths"]

    if args.model == "cnn_baseline" and "no_pretrained" in args.arms:
        logger.info("Bo qua nhanh 'no_pretrained' cho cnn_baseline (mo hinh nay von di "
                     "khong dung pretrained weights).")
        args.arms = [a for a in args.arms if a != "no_pretrained"]

    splits_csv = paths["splits_dir"] + "/plantvillage_splits.csv"
    if not Path(splits_csv).exists():
        df = prepare_and_save_splits(
            root_dir=paths["plantvillage_root"], group_regex=cfg["data"]["group_regex"],
            out_csv=splits_csv, val_ratio=cfg["data"]["val_ratio"],
            test_ratio=cfg["data"]["test_ratio"], seed=cfg["seed"],
        )
    else:
        df = pd.read_csv(splits_csv)

    class_to_idx = build_class_to_idx(df)

    results = []
    for arm_name in args.arms:
        set_seed(cfg["seed"])  # dam bao moi nhanh xuat phat tu cung dieu kien ngau nhien
        metrics = run_single_arm(cfg, args.model, arm_name, args.epochs, df, class_to_idx,
                                  device, logger)
        results.append({
            "arm": arm_name,
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "best_val_f1_macro": metrics["best_val_f1_macro"],
        })

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    out_dir = Path(paths["results_dir"]) / args.model / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "ablation_results.csv", index=False)

    logger.info("\n" + results_df.to_string(index=False))
    logger.info(f"Hoan tat ablation study. Ket qua luu tai: {out_dir / 'ablation_results.csv'}")


if __name__ == "__main__":
    main()
