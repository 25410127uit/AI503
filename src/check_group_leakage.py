"""
Script CHAN DOAN (chay 1 lan sau khi tai du lieu that, TRUOC khi huan luyen):
kiem tra xem gia dinh "group_regex trich xuat dung nhom cay/la goc" co con dung
voi bo du lieu thuc te da tai ve hay khong.

Ly do can kiem tra: neu ten file PlantVillage thuc te KHONG ma hoa quan he
"cung mot la goc" (vi du dat ten theo hash ngau nhien hoac so dem tang dan),
group_split() se tu dong fallback ve gan nhu chia theo tung anh don le (moi anh
la 1 group rieng) - khong sai ky thuat, nhung mat phan lon tac dung chong ro ri
du lieu ma phuong phap luan dang nhan manh. Script nay dinh luong 2 dieu:

  1. Thong ke group: trung binh bao nhieu anh / group. Neu ~1.0 -> gan nhu moi
     anh la 1 group rieng -> group_regex khong bat duoc quan he thuc su nao.
  2. Phat hien anh gan giong nhau (near-duplicate) bang perceptual hashing
     (average hash, khoang cach Hamming) DOC LAP voi group_id do build_index()
     gan - neu phat hien nhieu cap anh giong nhau nhung bi gan group_id KHAC
     nhau, group_regex dang bo sot cac nhom that.

Vi du chay:
    python -m src.check_group_leakage --root data/raw/plantvillage --sample-per-class 40
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from src.utils import load_config, get_logger
from src.datasets import build_index


def average_hash(image_path: str, hash_size: int = 8) -> np.ndarray:
    """Average hash don gian (khong can them thu vien imagehash): resize nho,
    chuyen xam, so sanh voi trung binh -> vector bit. Du de phat hien anh
    gan-trung-lap (near-duplicate), khong nham cho anh chi tuong tu ve noi dung."""
    img = Image.open(image_path).convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)
    return (arr > arr.mean()).flatten()


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum(a != b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="data/raw/plantvillage")
    parser.add_argument("--group-regex", type=str, default=None,
                         help="Mac dinh lay tu configs/config.yaml (data.group_regex)")
    parser.add_argument("--sample-per-class", type=int, default=40,
                         help="So anh lay mau moi lop de kiem tra near-duplicate "
                              "(kiem tra toan bo O(n^2) qua cham voi tap lon)")
    parser.add_argument("--near-dup-threshold", type=int, default=5,
                         help="Khoang cach Hamming <= nguong nay duoc coi la near-duplicate "
                              "(thang do 0-64 voi hash_size=8)")
    args = parser.parse_args()

    cfg = load_config("configs/config.yaml")
    group_regex = args.group_regex or cfg["data"]["group_regex"]
    logger = get_logger("check_group_leakage")

    df = build_index(args.root, group_regex)
    logger.info(f"Tong so anh: {len(df)} | Tong so group: {df['group_id'].nunique()}")

    # ---- 1. Thong ke so anh / group ----
    group_sizes = df.groupby("group_id").size()
    logger.info(
        f"Trung binh anh/group: {group_sizes.mean():.2f} | "
        f"median: {group_sizes.median():.0f} | max: {group_sizes.max()}"
    )
    frac_singleton = (group_sizes == 1).mean()
    logger.info(f"Ty le group chi co 1 anh (singleton): {frac_singleton * 100:.1f}%")

    if frac_singleton > 0.95:
        logger.warning(
            "CANH BAO: >95% group chi co 1 anh -> group_regex hau nhu KHONG bat duoc "
            "quan he 'cung la goc' nao trong ten file thuc te. Group-based split dang "
            "fallback gan nhu ve chia theo tung anh don le. Hay kiem tra thu cong mot vai "
            "ten file trong bo du lieu va dieu chinh 'group_regex' trong configs/config.yaml "
            "cho phu hop (hoac ghi nhan ro trong bao cao rang bo du lieu khong co cau truc "
            "nhom lap lai, nen group-split it tac dung hon du kien)."
        )
    else:
        logger.info("group_regex co ve dang bat duoc cau truc nhom trong ten file.")

    # ---- 2. Phat hien near-duplicate qua cac group khac nhau (mau ngau nhien moi lop) ----
    logger.info(f"Lay mau {args.sample_per_class} anh/lop de kiem tra near-duplicate qua cac group...")
    sampled = (
        df.groupby("class_name", group_keys=False)
        .apply(lambda g: g.sample(n=min(args.sample_per_class, len(g)), random_state=42))
    )

    hashes = {}
    for _, row in sampled.iterrows():
        try:
            hashes[row["filepath"]] = average_hash(row["filepath"])
        except Exception as e:
            logger.warning(f"Khong doc duoc anh {row['filepath']}: {e}")

    filepaths = list(hashes.keys())
    fp_to_group = dict(zip(sampled["filepath"], sampled["group_id"]))

    cross_group_near_dup = 0
    total_pairs_checked = 0
    examples = []
    for fp1, fp2 in combinations(filepaths, 2):
        if fp_to_group[fp1] == fp_to_group[fp2]:
            continue  # cung group roi, khong can kiem tra
        total_pairs_checked += 1
        dist = hamming_distance(hashes[fp1], hashes[fp2])
        if dist <= args.near_dup_threshold:
            cross_group_near_dup += 1
            if len(examples) < 5:
                examples.append((fp1, fp2, dist))

    logger.info(f"Da kiem tra {total_pairs_checked} cap anh khac group (trong mau).")
    logger.info(f"So cap near-duplicate NHUNG bi gan KHAC group_id: {cross_group_near_dup}")

    if cross_group_near_dup > 0:
        logger.warning(
            "CANH BAO: phat hien anh gan giong nhau nhung duoc gan group_id khac nhau -> "
            "group_regex co the dang BO SOT quan he 'cung la goc', dan den ro ri du lieu "
            "nhe giua cac split du da dung group-based split. Vi du (duong dan, duong dan, "
            f"khoang cach Hamming): {examples}"
        )
    else:
        logger.info("Khong phat hien near-duplicate xuyen group trong mau kiem tra - "
                     "group_regex co ve an toan (it nhat voi mau da kiem tra).")

    logger.info(
        "Luu y: day la kiem tra THONG KE tren MAU, khong phai chung minh tuyet doi. "
        "Ket qua nen duoc bao cao trong phan Phuong phap / Han che cua khoa luan."
    )


if __name__ == "__main__":
    main()
