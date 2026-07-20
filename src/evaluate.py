"""
Tinh toan va luu cac chi so danh gia: Accuracy, Precision, Recall, F1-score,
Confusion Matrix. Dung chung cho danh gia tren tap test (lab) va tap PlantDoc
(domain gap) cung nhu robustness test.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def run_inference(model, dataloader: DataLoader, device) -> tuple:
    """Chay inference tren toan bo dataloader, tra ve (y_true, y_pred, y_prob)."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in tqdm(dataloader, desc="Inference", leave=False):
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1).cpu().numpy()

        all_labels.append(labels.numpy())
        all_preds.append(preds)
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    return y_true, y_pred, y_prob


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list) -> dict:
    """Tinh Accuracy, Precision/Recall/F1 (macro + weighted), va per-class report."""
    accuracy = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Truyen labels=range(len(class_names)) tuong minh: neu mot split (vi du tap test
    # nho, hoac tap PlantDoc sau khi loc theo bang anh xa lop) khong xuat hien du tat
    # ca cac lop, classification_report se bao loi neu chi dua vao target_names.
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names,
        output_dict=True, zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "per_class_report": report,
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list,
                           out_path: str, normalize: bool = True, figsize=(14, 12)) -> None:
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-8)
        fmt = ".2f"
    else:
        fmt = "d"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=False, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, cbar=True)
    plt.xlabel("Nhan du doan")
    plt.ylabel("Nhan thuc te")
    plt.title("Confusion Matrix" + (" (chuan hoa)" if normalize else ""))
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_metrics(metrics: dict, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def compare_models(results_dir: str, model_names: list) -> pd.DataFrame:
    """Doc file metrics.json cua nhieu mo hinh va gop thanh 1 bang so sanh."""
    rows = []
    for name in model_names:
        metrics_path = Path(results_dir) / name / "metrics.json"
        if not metrics_path.exists():
            continue
        with open(metrics_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        rows.append({
            "model": name,
            "accuracy": m["accuracy"],
            "precision_macro": m["precision_macro"],
            "recall_macro": m["recall_macro"],
            "f1_macro": m["f1_macro"],
        })
    return pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
