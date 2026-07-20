"""
Module xu ly du lieu:
  1. build_index(): quet thu muc anh -> DataFrame [filepath, class_name, group_id]
  2. group_split(): chia train/val/test theo group_id (cay/la goc) de tranh ro ri du lieu
  3. LeafDataset: torch Dataset doc anh + augmentation (albumentations)
  4. get_transforms(): pipeline augmentation cho train / eval

Quy uoc ten file quan trong: nhieu anh co the la cac goc chup / ban sao augment cua
CUNG MOT la goc. Neu ten file khong the trich xuat group_id tin cay, dung ca ten file
(khong co phan mo rong) lam group_id rieng (tuong duong 1 anh = 1 group) - an toan hon
la gop nham anh khac la vao chung group.
"""
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def build_index(root_dir: str, group_regex: str) -> pd.DataFrame:
    """
    Quet thu muc dang:
        root_dir/
            Tomato___Early_blight/
                img_0001.jpg
                ...
            Tomato___healthy/
                ...
    Tra ve DataFrame voi cot: filepath, class_name, group_id
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc du lieu: {root_dir}")

    pattern = re.compile(group_regex)
    records = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        class_name = class_dir.name
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.suffix not in IMG_EXTENSIONS:
                continue
            match = pattern.match(img_path.name)
            group_id = match.group("base_id") if match else img_path.stem
            records.append({
                "filepath": str(img_path),
                "class_name": class_name,
                "group_id": f"{class_name}__{group_id}",
            })

    if not records:
        raise RuntimeError(f"Khong tim thay anh nao trong {root_dir}")

    df = pd.DataFrame.from_records(records)
    return df


def group_split(df: pd.DataFrame, val_ratio: float = 0.15, test_ratio: float = 0.15,
                 seed: int = 42) -> pd.DataFrame:
    """
    Chia train/val/test theo group_id (khong chia ngau nhien theo tung anh don le)
    de cac anh cung mot cay/la goc khong bi vua nam trong train vua nam trong test.
    Them cot 'split' vao DataFrame va tra ve.
    """
    df = df.copy()

    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(df, groups=df["group_id"]))
    df_trainval = df.iloc[trainval_idx]
    df_test = df.iloc[test_idx]

    relative_val_ratio = val_ratio / (1.0 - test_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=relative_val_ratio, random_state=seed)
    train_idx, val_idx = next(gss2.split(df_trainval, groups=df_trainval["group_id"]))
    df_train = df_trainval.iloc[train_idx]
    df_val = df_trainval.iloc[val_idx]

    df.loc[df_train.index, "split"] = "train"
    df.loc[df_val.index, "split"] = "val"
    df.loc[df_test.index, "split"] = "test"

    # Kiem tra khong ro ri: giao cua tap group giua cac split phai rong
    groups_train = set(df_train["group_id"])
    groups_val = set(df_val["group_id"])
    groups_test = set(df_test["group_id"])
    assert not (groups_train & groups_val), "Ro ri du lieu giua train/val!"
    assert not (groups_train & groups_test), "Ro ri du lieu giua train/test!"
    assert not (groups_val & groups_test), "Ro ri du lieu giua val/test!"

    return df


def build_class_to_idx(df: pd.DataFrame) -> dict:
    classes = sorted(df["class_name"].unique())
    return {c: i for i, c in enumerate(classes)}


def get_transforms(image_size: int, split: str, aug_cfg: Optional[dict] = None):
    """Pipeline augmentation. 'train' co augment manh, 'val'/'test' chi resize+normalize."""
    aug_cfg = aug_cfg or {}
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    if split == "train":
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=aug_cfg.get("horizontal_flip", 0.5)),
            A.VerticalFlip(p=aug_cfg.get("vertical_flip", 0.2)),
            A.Rotate(limit=aug_cfg.get("rotation_degrees", 20), p=0.5),
            A.RandomBrightnessContrast(p=aug_cfg.get("brightness_contrast", 0.3)),
            A.GaussianBlur(blur_limit=(3, 5), p=aug_cfg.get("gaussian_blur_prob", 0.1)),
            A.CoarseDropout(num_holes_range=(1, 4),
                             hole_height_range=(int(image_size * 0.05), int(image_size * 0.1)),
                             hole_width_range=(int(image_size * 0.05), int(image_size * 0.1)),
                             p=aug_cfg.get("coarse_dropout_prob", 0.15)),
            A.Normalize(mean=imagenet_mean, std=imagenet_std),
            ToTensorV2(),
        ])

    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=imagenet_mean, std=imagenet_std),
        ToTensorV2(),
    ])


class LeafDataset(Dataset):
    """Doc anh la cay tu DataFrame [filepath, class_name] va ap dung augmentation."""

    def __init__(self, df: pd.DataFrame, class_to_idx: dict, transform=None):
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["filepath"])
        if image is None:
            raise FileNotFoundError(f"Khong doc duoc anh: {row['filepath']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = self.class_to_idx[row["class_name"]]

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        return image, label

    def get_class_counts(self) -> np.ndarray:
        counts = np.zeros(len(self.class_to_idx), dtype=np.int64)
        for cls, idx in self.class_to_idx.items():
            counts[idx] = (self.df["class_name"] == cls).sum()
        return counts


def prepare_and_save_splits(root_dir: str, group_regex: str, out_csv: str,
                             val_ratio: float, test_ratio: float, seed: int) -> pd.DataFrame:
    """Tien ich tien xu ly toan bo: quet thu muc -> chia group -> luu CSV."""
    df = build_index(root_dir, group_regex)
    df = group_split(df, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[OK] Da luu {len(df)} dong vao {out_csv}")
    print(df["split"].value_counts())
    return df
