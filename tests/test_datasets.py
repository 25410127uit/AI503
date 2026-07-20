"""
Unit test cho src/datasets.py: tap trung vao tinh chat QUAN TRONG NHAT ve phuong
phap luan - group_split() khong duoc de group_id nao xuat hien o nhieu hon 1 split.
Dung anh gia lap (numpy array ghi ra file tam) de khong phu thuoc du lieu that.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.datasets import build_index, group_split, build_class_to_idx, LeafDataset, get_transforms


@pytest.fixture
def fake_dataset_dir(tmp_path):
    """Tao bo du lieu gia: 2 lop, moi lop 20 'group' (la goc), moi group 3 anh
    (mo phong cac ban augment/goc chup khac nhau cua CUNG mot la)."""
    rng = np.random.RandomState(0)
    classes = ["ClassA", "ClassB"]
    for cls in classes:
        cls_dir = tmp_path / cls
        cls_dir.mkdir()
        for group_idx in range(20):
            for aug_idx in range(3):
                img = rng.randint(0, 255, (16, 16, 3), dtype=np.uint8)
                fname = f"leaf{group_idx:03d}_{aug_idx}.jpg"
                cv2.imwrite(str(cls_dir / fname), img)
    return tmp_path


GROUP_REGEX = r"^(?P<base_id>.+?)(?:_\d+)?\.(jpg|jpeg|png|JPG|JPEG|PNG)$"


def test_build_index_extracts_expected_group_structure(fake_dataset_dir):
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    assert len(df) == 2 * 20 * 3  # 2 lop x 20 group x 3 anh
    # moi group phai co dung 3 anh (3 anh cung group_id)
    group_sizes = df.groupby("group_id").size()
    assert (group_sizes == 3).all()


def test_group_split_no_leakage_between_splits(fake_dataset_dir):
    """Kiem tra CHINH: khong group_id nao duoc xuat hien o nhieu hon 1 trong 3 split.
    Day la tinh chat quan trong nhat cua toan bo phuong phap luan chia du lieu."""
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    df_split = group_split(df, val_ratio=0.2, test_ratio=0.2, seed=42)

    groups_by_split = {
        split: set(df_split[df_split["split"] == split]["group_id"])
        for split in ["train", "val", "test"]
    }
    assert groups_by_split["train"] & groups_by_split["val"] == set()
    assert groups_by_split["train"] & groups_by_split["test"] == set()
    assert groups_by_split["val"] & groups_by_split["test"] == set()


def test_group_split_all_rows_assigned(fake_dataset_dir):
    """Moi dong deu phai duoc gan vao dung 1 trong 3 split, khong duoc bo sot."""
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    df_split = group_split(df, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert df_split["split"].isna().sum() == 0
    assert set(df_split["split"].unique()) <= {"train", "val", "test"}
    assert len(df_split) == len(df)


def test_group_split_reproducible_with_same_seed(fake_dataset_dir):
    """Cung mot seed phai cho ra cung mot ket qua chia (tai lap duoc)."""
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    split1 = group_split(df.copy(), val_ratio=0.2, test_ratio=0.2, seed=123)
    split2 = group_split(df.copy(), val_ratio=0.2, test_ratio=0.2, seed=123)
    pd.testing.assert_series_equal(
        split1.sort_values("filepath")["split"].reset_index(drop=True),
        split2.sort_values("filepath")["split"].reset_index(drop=True),
    )


def test_group_split_different_seeds_can_differ(fake_dataset_dir):
    """Seed khac nhau NEN cho ket qua chia khac nhau (kiem tra seed thuc su co tac dung)."""
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    split1 = group_split(df.copy(), val_ratio=0.2, test_ratio=0.2, seed=1)
    split2 = group_split(df.copy(), val_ratio=0.2, test_ratio=0.2, seed=2)
    s1 = split1.sort_values("filepath")["split"].reset_index(drop=True)
    s2 = split2.sort_values("filepath")["split"].reset_index(drop=True)
    assert not s1.equals(s2)


def test_build_class_to_idx_covers_all_classes(fake_dataset_dir):
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    class_to_idx = build_class_to_idx(df)
    assert set(class_to_idx.keys()) == {"ClassA", "ClassB"}
    assert set(class_to_idx.values()) == {0, 1}


def test_leaf_dataset_returns_correct_shape_and_label(fake_dataset_dir):
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    class_to_idx = build_class_to_idx(df)
    transform = get_transforms(image_size=64, split="test")
    dataset = LeafDataset(df, class_to_idx, transform=transform)

    image, label = dataset[0]
    assert image.shape == (3, 64, 64)
    assert label in class_to_idx.values()


def test_leaf_dataset_get_class_counts_matches_dataframe(fake_dataset_dir):
    df = build_index(str(fake_dataset_dir), GROUP_REGEX)
    class_to_idx = build_class_to_idx(df)
    dataset = LeafDataset(df, class_to_idx, transform=None)
    counts = dataset.get_class_counts()
    assert counts.sum() == len(df)
    assert counts[class_to_idx["ClassA"]] == (df["class_name"] == "ClassA").sum()
