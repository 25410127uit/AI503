"""
Ung dung demo Streamlit: nguoi dung tai anh la cay len, chon mo hinh, nhan ket qua
chan doan (top-k lop benh) kem giai thich truc quan (Grad-CAM cho CNN/ResNet/
EfficientNet, Attention Rollout cho ViT-B/16).

Chay:
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))  # cho phep import 'src'

from src.utils import load_config, get_device
from src.models import build_model, is_transformer, get_gradcam_target_layer
from src.explain.gradcam import compute_gradcam, overlay_heatmap as gradcam_overlay
from src.explain.attention_rollout import compute_attention_rollout, overlay_heatmap as rollout_overlay

st.set_page_config(page_title="Chan doan benh cay trong qua anh la", layout="wide")


@st.cache_resource
def load_config_cached(config_path: str = "configs/config.yaml"):
    return load_config(config_path)


@st.cache_resource
def load_model_cached(model_type: str, checkpoint_path: str, _device):
    checkpoint = torch.load(checkpoint_path, map_location=_device)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    model = build_model(model_type, num_classes=len(class_to_idx), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(_device)
    model.eval()
    return model, class_to_idx, idx_to_class


def preprocess_for_display(uploaded_file, image_size: int) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (image_size, image_size))
    return image_rgb


def predict_topk(model, image_rgb: np.ndarray, device, idx_to_class: dict, k: int = 5):
    from src.explain.gradcam import preprocess_image
    input_tensor = preprocess_image(image_rgb).to(device)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
    topk_probs, topk_idx = probs.topk(k)
    return [(idx_to_class[i.item()], p.item()) for p, i in zip(topk_probs, topk_idx)]


def main():
    st.title("🌿 Chan doan benh cay trong qua anh la (Deep Learning + XAI)")
    st.caption(
        "Demo phuc vu khoa luan tot nghiep - He thong phat hien va phan loai benh cay "
        "trong qua anh la su dung CNN / ResNet50 / EfficientNet-B0 / ViT-B16, tich hop "
        "Grad-CAM / Attention Rollout de giai thich ket qua."
    )

    cfg = load_config_cached()
    device = get_device()

    with st.sidebar:
        st.header("Cau hinh")
        model_type = st.selectbox(
            "Chon mo hinh",
            options=["resnet50", "efficientnet_b0", "cnn_baseline", "vit_b16"],
            format_func=lambda x: {
                "resnet50": "ResNet50 (Transfer Learning)",
                "efficientnet_b0": "EfficientNet-B0 (Transfer Learning)",
                "cnn_baseline": "CNN Baseline (huan luyen tu dau)",
                "vit_b16": "Vision Transformer (ViT-B/16)",
            }[x],
        )
        topk = st.slider("So luong lop hien thi (top-k)", min_value=1, max_value=10, value=5)
        show_explain = st.checkbox("Hien thi giai thich truc quan (XAI)", value=True)

        st.markdown("---")
        st.caption(
            "⚠️ Luu y: mo hinh duoc huan luyen chu yeu tren du lieu PlantVillage (anh nen "
            "don gian, chup trong dieu kien phong thi nghiem). Do chinh xac tren anh chup "
            "thuc te ngoai dong ruong co the thap hon do domain gap - xem bao cao danh gia "
            "domain gap trong khoa luan de biet chi tiet."
        )

    checkpoint_path = Path(cfg["paths"]["checkpoints_dir"]) / model_type / "best.pt"
    if not checkpoint_path.exists():
        st.error(
            f"Chua tim thay checkpoint cho mo hinh '{model_type}' tai {checkpoint_path}.\n"
            f"Hay chay: python -m src.train --model {model_type}"
        )
        return

    model, class_to_idx, idx_to_class = load_model_cached(model_type, str(checkpoint_path), device)

    uploaded_file = st.file_uploader("Tai len anh la cay", type=["jpg", "jpeg", "png"])

    if uploaded_file is None:
        st.info("Vui long tai len mot anh la cay de bat dau chan doan.")
        return

    image_size = cfg["data"]["image_size"]
    image_rgb = preprocess_for_display(uploaded_file, image_size)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Anh dau vao")
        st.image(image_rgb, use_column_width=True)

    predictions = predict_topk(model, image_rgb, device, idx_to_class, k=topk)
    top1_class, top1_prob = predictions[0]

    with col1:
        st.subheader("Ket qua chan doan")
        st.markdown(f"**Du doan chinh:** `{top1_class}` ({top1_prob * 100:.1f}%)")
        for cls, prob in predictions:
            st.progress(prob, text=f"{cls}: {prob * 100:.1f}%")

    with col2:
        if show_explain:
            st.subheader("Giai thich truc quan (XAI)")
            with st.spinner("Dang tinh toan ban do giai thich..."):
                if is_transformer(model_type):
                    heatmap, pred_class = compute_attention_rollout(model, image_rgb, device)
                    overlay = rollout_overlay(image_rgb, heatmap)
                    method_name = "Attention Rollout (ViT-B/16)"
                else:
                    target_layer = get_gradcam_target_layer(model, model_type)
                    heatmap, pred_class = compute_gradcam(
                        model, target_layer, image_rgb, device,
                        target_class=class_to_idx[top1_class],
                    )
                    overlay = gradcam_overlay(image_rgb, heatmap)
                    method_name = "Grad-CAM"

            st.image(overlay, caption=f"{method_name} - vung anh huong den du doan",
                     use_column_width=True)
            st.caption(
                "Vung mau do/vang the hien khu vuc anh huong nhieu nhat den quyet dinh "
                "phan loai cua mo hinh. Ly tuong la vung nay trung voi vet benh tren la; "
                "neu vung nay tap trung vao nen (khong phai la), ket qua chan doan can "
                "duoc xem xet than trong hon (xem phan tam soat capture bias trong bao cao)."
            )
        else:
            st.info("Bat tuy chon 'Hien thi giai thich truc quan' o thanh ben de xem Grad-CAM "
                     "/ Attention Rollout.")


if __name__ == "__main__":
    main()
