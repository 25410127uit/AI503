# Phát hiện và phân loại bệnh cây trồng qua ảnh lá sử dụng Deep Learning

Pipeline đầy đủ cho đồ án: tiền xử lý dữ liệu → huấn luyện 4 mô hình
(CNN baseline, ResNet50, EfficientNet-B0, ViT-B/16) → đánh giá (metrics, domain gap,
robustness, tầm soát capture bias) → Explainable AI (Grad-CAM / Attention Rollout /
SHAP) → demo Streamlit.

## Cấu trúc thư mục

```
plant_disease_project/
├── Colab_BenhCayTrong.ipynb       # notebook chạy toàn bộ pipeline trên Google Colab
├── configs/
│   └── config.yaml                # toàn bộ cấu hình (đường dẫn, hyperparameters...)
├── data/
│   ├── raw/plantvillage/<class>/*.jpg
│   ├── raw/plantdoc/<class>/*.jpg
│   └── splits/                    # file CSV split + bảng ánh xạ lớp (tự sinh/khai báo)
├── src/
│   ├── utils.py                   # seed, config, logger, checkpoint
│   ├── losses.py                  # Focal Loss, class weighting
│   ├── datasets.py                # group-based split, Dataset, augmentation
│   ├── models.py                  # factory 4 kiến trúc + tiện ích cho XAI
│   ├── train.py                   # script huấn luyện chính
│   ├── evaluate.py                # metrics, confusion matrix
│   ├── domain_gap.py              # đánh giá PlantVillage -> PlantDoc
│   ├── robustness.py              # kiểm tra độ bền vững (blur/noise/brightness/occlusion)
│   ├── ablation.py                # ablation study (augmentation/focal loss/pretrained)
│   ├── capture_bias_check.py      # tầm soát capture bias của PlantVillage
│   ├── check_group_leakage.py     # kiểm chứng giả định group-based split với data thật
│   ├── predict.py                 # dự đoán nhanh 1 ảnh từ dòng lệnh (CLI, không cần Streamlit)
│   └── explain/
│       ├── gradcam.py             # Grad-CAM (CNN/ResNet50/EfficientNet)
│       ├── attention_rollout.py   # Attention Rollout (ViT-B/16)
│       └── shap_explain.py        # SHAP (mở rộng, tùy chọn)
├── app/
│   └── streamlit_app.py           # demo web app
├── tests/                         # pytest unit tests (34 test, xem muc "Kiem thu")
├── scripts/
│   └── run_all.sh                 # chạy toàn bộ pipeline end-to-end
└── requirements.txt
```

## Cài đặt

```bash
python -m venv venv && source venv/bin/activate     # khuyến nghị (hoặc dùng Colab)
pip install -r requirements.txt
```

**Trên Google Colab:** Colab đã có sẵn `torch`/`torchvision` khớp driver GPU (T4). Mở
`requirements.txt`, xoá hoặc comment 2 dòng `torch==`/`torchvision==` trước khi cài, để
tránh cài đè làm mất tương thích CUDA:
```bash
pip install -r requirements.txt --no-deps  # hoặc xoá 2 dòng torch/torchvision trước
```

## Chuẩn bị dữ liệu

1. Tải **PlantVillage** (~54.000 ảnh, 38 lớp) và giải nén vào `data/raw/plantvillage/`,
   mỗi lớp là một thư mục con (đúng định dạng gốc trên Kaggle).
2. Tải **PlantDoc** (~2.598 ảnh, 27-28 lớp, [repo gốc](https://github.com/pratikkayal/PlantDoc-Dataset))
   vào `data/raw/plantdoc/` theo cùng định dạng (mỗi lớp một thư mục con).
3. **⚠️ Bước bắt buộc trước khi huấn luyện — kiểm chứng giả định group-based split:**
   ```bash
   python -m src.check_group_leakage --root data/raw/plantvillage
   ```
   `group_regex` trong `configs/config.yaml` giả định tên file mã hoá quan hệ "cùng một
   lá gốc" (dạng `<id>_<số_augment>.jpg`). Tên file PlantVillage thực tế tải về có thể
   KHÔNG theo quy ước này (ví dụ đặt tên theo hash ngẫu nhiên). Script trên kiểm tra
   thống kê số ảnh/nhóm và dò ảnh gần giống nhau bị gán khác nhóm (perceptual hashing)
   để phát hiện sớm nếu `group_regex` cần điều chỉnh. Nếu >95% nhóm chỉ có 1 ảnh, script
   sẽ cảnh báo — khi đó cần xem thủ công vài tên file thực tế và sửa `group_regex` cho
   phù hợp, hoặc ghi nhận rõ trong báo cáo rằng bộ dữ liệu không có cấu trúc lặp lại nên
   group-split ít tác dụng hơn dự kiến (đây là kết quả hợp lệ, không phải lỗi).
4. Bảng ánh xạ lớp `data/splits/class_mapping_pv_pd.csv` **đã được điền sẵn** (28 lớp
   giao nhau, dựa trên tên thư mục thật của PlantDoc trên GitHub và tên lớp chuẩn của
   PlantVillage). Lưu ý quan trọng cần kiểm tra lại thủ công trước khi dùng cho đồ án:
   - Các thư mục PlantDoc dạng `"<cây> leaf"` (không ghi rõ bệnh) được giả định là ảnh
     lá khỏe và ánh xạ sang lớp `..._healthy` — đây là quy ước phổ biến trong các
     nghiên cứu domain-gap PlantVillage↔PlantDoc, nhưng nên xem qua vài ảnh mẫu để
     xác nhận (một số ảnh "leaf" có thể lẫn lá hơi bệnh).
   - 10 lớp của PlantVillage không có lớp tương ứng trong PlantDoc (ví dụ
     `Grape___Esca_(Black_Measles)`, `Orange___Haunglongbing_(Citrus_greening)`,
     `Tomato___Target_Spot`...) — đúng như mô tả trong đề cương, các lớp này bị loại
     khỏi đánh giá domain gap.
   - Nếu bạn dùng bản PlantDoc đã qua xử lý khác (ví dụ bản Kaggle đã đổi tên file),
     hãy đối chiếu lại tên thư mục thực tế và chỉnh sửa file CSV cho khớp.

## Chạy trên Google Colab (khuyến nghị)

File **`Colab_BenhCayTrong.ipynb`** ở thư mục gốc chứa toàn bộ pipeline dưới dạng
notebook sẵn sàng chạy trên Colab: mở file này trong Colab (File → Upload notebook,
hoặc kéo thả), bật GPU T4 (Runtime → Change runtime type), rồi chạy lần lượt từng
cell — không cần tự gõ lệnh terminal. Notebook bao gồm: upload mã nguồn, cài đặt thư
viện (có xử lý riêng để không phá vỡ torch/CUDA sẵn có của Colab), tải PlantVillage
(Kaggle API) và PlantDoc (GitHub), kiểm chứng group-split, chạy pytest, huấn luyện cả
4 mô hình, đánh giá đầy đủ (domain gap/robustness/ablation/capture bias), xem nhanh
kết quả, chạy thử demo Streamlit qua localtunnel, và nén kết quả để tải về.

## Chạy từng bước (thủ công, không dùng notebook)

```bash
# 1. Chia train/val/test theo cây/lá gốc (group-based, tránh rò rỉ dữ liệu)
python -m src.train --model resnet50 --rebuild-splits   # tự tạo split ở lần chạy đầu

# 2. Huấn luyện từng mô hình
python -m src.train --model cnn_baseline
python -m src.train --model resnet50
python -m src.train --model efficientnet_b0
python -m src.train --model vit_b16

# 3. Đánh giá domain gap (PlantVillage -> PlantDoc, trên tập lớp giao nhau)
python -m src.domain_gap --model resnet50

# 4. Kiểm tra robustness (blur/noise/brightness/occlusion)
python -m src.robustness --model resnet50

# 5. Ablation study (đo đóng góp của augmentation / focal loss / pretrained weights)
python -m src.ablation --model resnet50 --epochs 10
python -m src.ablation --model resnet50 --epochs 10 --arms full no_augmentation no_pretrained

# 6. Tầm soát capture bias (random-noise baseline + Grad-CAM lá-vs-nền)
python -m src.capture_bias_check --model resnet50

# 7. (Tùy chọn) SHAP — bật explain.shap_enabled: true trong config.yaml trước
python -m src.explain.shap_explain --model resnet50

# 8. Chạy demo
streamlit run app/streamlit_app.py

# 9. Dự đoán nhanh 1 ảnh từ dòng lệnh (không cần mở Streamlit)
python -m src.predict --image path/to/leaf.jpg --model resnet50 --topk 3 --explain
```

## Kiểm thử (pytest)

```bash
pip install pytest   # đã có trong requirements.txt
pytest
```
34 unit test bao phủ: Focal Loss / class weighting (`tests/test_losses.py`), forward
pass của cả 4 kiến trúc + Grad-CAM target layer (`tests/test_models.py`), và **kiểm tra
quan trọng nhất về mặt phương pháp luận** — group-based split không rò rỉ dữ liệu giữa
train/val/test (`tests/test_datasets.py`). Chạy lại bộ test này sau bất kỳ thay đổi nào
trong `src/` để đảm bảo không phá vỡ các tính chất đã được kiểm chứng.

Hoặc chạy toàn bộ end-to-end: `bash scripts/run_all.sh`

## Kết quả sinh ra

- `checkpoints/<model>/best.pt` — trọng số mô hình tốt nhất theo F1-macro trên tập val.
- `results/<model>/config_used.yaml` — snapshot toàn bộ cấu hình đã dùng cho lần chạy đó
  (bao gồm mọi override từ dòng lệnh), phục vụ tái lập chính xác kết quả.
- `results/<model>/metrics.json`, `confusion_matrix.png`, `history.csv` — kết quả trên tập
  test PlantVillage (lab).
- `results/<model>/domain_gap/` — kết quả đánh giá trên PlantDoc (thực địa).
- `results/<model>/robustness/robustness_results.csv` — accuracy dưới các điều kiện chụp
  ảnh không lý tưởng.
- `results/<model>/ablation/ablation_results.csv` — so sánh accuracy/F1 giữa các nhánh
  ablation (đầy đủ / tắt augmentation / tắt focal loss / tắt xử lý mất cân bằng lớp /
  không dùng pretrained weights).
- `results/<model>/capture_bias_check.json` — baseline nhiễu ngẫu nhiên + tỷ lệ Grad-CAM
  rơi vào vùng lá so với nền.

## Ghi chú kỹ thuật quan trọng

- **Group-based split**: các ảnh cùng một lá/cây gốc luôn nằm trong cùng một tập
  (train/val/test) để tránh rò rỉ dữ liệu đánh giá lạc quan giả tạo.
- **Grad-CAM vs Attention Rollout**: Grad-CAM chỉ áp dụng cho CNN/ResNet50/EfficientNet
  (có feature map dạng lưới); ViT-B/16 dùng Attention Rollout vì Transformer không có
  feature map không gian tương đương.
- **Domain gap** chỉ được tính trên tập lớp giao nhau giữa PlantVillage và PlantDoc
  (sau khi lập bảng ánh xạ lớp), không phải toàn bộ 38 lớp.
- **Capture bias**: PlantVillage đã được ghi nhận trong tài liệu độc lập là có thiên
  lệch nền/ánh sáng theo lớp; `capture_bias_check.py` cung cấp 2 phép đối chiếu để
  không đánh giá quá lạc quan chỉ dựa vào accuracy trên tập lab.
