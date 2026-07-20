#!/usr/bin/env bash
# Chay toan bo pipeline tu dau den cuoi.
# Gia dinh: du lieu PlantVillage da duoc dat tai data/raw/plantvillage/<class>/*.jpg
#           du lieu PlantDoc da duoc dat tai data/raw/plantdoc/<class>/*.jpg
#           file anh xa lop da duoc tao tai data/splits/class_mapping_pv_pd.csv
set -e

CONFIG=configs/config.yaml
MODELS=(cnn_baseline resnet50 efficientnet_b0 vit_b16)

echo "===== BUOC 1: Chuan bi & chia du lieu (group-based split) ====="
python -c "
from src.utils import load_config
from src.datasets import prepare_and_save_splits
cfg = load_config('$CONFIG')
prepare_and_save_splits(
    root_dir=cfg['paths']['plantvillage_root'],
    group_regex=cfg['data']['group_regex'],
    out_csv=cfg['paths']['splits_dir'] + '/plantvillage_splits.csv',
    val_ratio=cfg['data']['val_ratio'],
    test_ratio=cfg['data']['test_ratio'],
    seed=cfg['seed'],
)
"

for MODEL in "${MODELS[@]}"; do
    echo "===== BUOC 2: Huan luyen mo hinh: ${MODEL} ====="
    python -m src.train --config "$CONFIG" --model "$MODEL"

    echo "===== BUOC 3: Danh gia domain gap (PlantVillage -> PlantDoc): ${MODEL} ====="
    python -m src.domain_gap --config "$CONFIG" --model "$MODEL"

    echo "===== BUOC 4: Kiem tra robustness: ${MODEL} ====="
    python -m src.robustness --config "$CONFIG" --model "$MODEL"

    echo "===== BUOC 4b: Ablation study: ${MODEL} ====="
    python -m src.ablation --config "$CONFIG" --model "$MODEL" --epochs 10
done

echo "===== BUOC 5: Tam soat capture bias (PlantVillage) ====="
python -m src.capture_bias_check --config "$CONFIG" --model resnet50

echo "===== BUOC 6: Chay demo Streamlit ====="
echo "streamlit run app/streamlit_app.py"

echo "Hoan tat toan bo pipeline. Xem ket qua trong thu muc results/"
