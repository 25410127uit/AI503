"""
Du doan nhanh 1 anh tu dong lenh - khong can mo Streamlit. Huu ich khi cham bai,
kiem tra nhanh checkpoint, hoac tich hop vao script/pipeline khac.

Vi du chay:
    python -m src.predict --image path/to/leaf.jpg --model resnet50
    python -m src.predict --image path/to/leaf.jpg --model vit_b16 --topk 3 --explain --out overlay.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import torch

from src.utils import load_config, get_device
from src.models import build_model, is_transformer, get_gradcam_target_layer
from src.explain.gradcam import compute_gradcam, overlay_heatmap as gradcam_overlay, preprocess_image
from src.explain.attention_rollout import compute_attention_rollout, overlay_heatmap as rollout_overlay


def load_image(path: str, image_size: int):
    image_bgr = cv2.imread(path)
    if image_bgr is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(image_rgb, (image_size, image_size))


def predict(model, image_rgb, device, idx_to_class, topk: int = 5):
    input_tensor = preprocess_image(image_rgb).to(device)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
    topk_probs, topk_idx = probs.topk(min(topk, len(idx_to_class)))
    return [(idx_to_class[i.item()], p.item()) for p, i in zip(topk_probs, topk_idx)]


def main():
    parser = argparse.ArgumentParser(description="Du doan benh cay tu 1 anh la don le.")
    parser.add_argument("--image", type=str, required=True, help="Duong dan anh la can du doan")
    parser.add_argument("--model", type=str, default="resnet50",
                         choices=["cnn_baseline", "resnet50", "efficientnet_b0", "vit_b16"])
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None,
                         help="Duong dan checkpoint tuy chinh (mac dinh: checkpoints/<model>/best.pt)")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--explain", action="store_true",
                         help="Xuat them anh overlay Grad-CAM/Attention Rollout")
    parser.add_argument("--out", type=str, default=None,
                         help="Duong dan luu anh overlay (mac dinh: <ten_anh>_explain.jpg)")
    parser.add_argument("--json", action="store_true", help="In ket qua dang JSON (de script khac doc)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()

    ckpt_path = args.checkpoint or f"{cfg['paths']['checkpoints_dir']}/{args.model}/best.pt"
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(
            f"Khong tim thay checkpoint tai {ckpt_path}. Hay huan luyen truoc bang: "
            f"python -m src.train --model {args.model}"
        )

    checkpoint = torch.load(ckpt_path, map_location=device)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    model = build_model(args.model, num_classes=len(class_to_idx), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_rgb = load_image(args.image, cfg["data"]["image_size"])
    predictions = predict(model, image_rgb, device, idx_to_class, topk=args.topk)

    if args.json:
        print(json.dumps([{"class": c, "probability": p} for c, p in predictions],
                          ensure_ascii=False, indent=2))
    else:
        print(f"\nKet qua du doan cho: {args.image}")
        print(f"Mo hinh: {args.model} (checkpoint: {ckpt_path})\n")
        for rank, (cls, prob) in enumerate(predictions, start=1):
            bar = "#" * int(prob * 40)
            print(f"  {rank}. {cls:<45s} {prob * 100:5.1f}%  {bar}")

    if args.explain:
        top1_class = predictions[0][0]
        if is_transformer(args.model):
            heatmap, _ = compute_attention_rollout(model, image_rgb, device)
            overlay = rollout_overlay(image_rgb, heatmap)
        else:
            target_layer = get_gradcam_target_layer(model, args.model)
            heatmap, _ = compute_gradcam(model, target_layer, image_rgb, device,
                                          target_class=class_to_idx[top1_class])
            overlay = gradcam_overlay(image_rgb, heatmap)

        out_path = args.out or str(Path(args.image).with_suffix("")) + "_explain.jpg"
        cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if not args.json:
            print(f"\nĐã lưu ảnh giải thích trực quan tại: {out_path}")


if __name__ == "__main__":
    main()
