"""
Attention Rollout (Abnar & Zuidema, 2020) cho ViT-B/16.

Ly do khong dung Grad-CAM cho ViT: Grad-CAM nguyen ban duoc thiet ke cho feature map
tich chap dang luoi khong gian (CNN/ResNet/EfficientNet). Vision Transformer xu ly
anh nhu chuoi patch token va khong co feature map dang luoi tuong duong, nen ap dung
Grad-CAM truc tiep len ViT khong co y nghia dien giai tuong duong. Attention Rollout
tong hop attention weights qua tat ca cac lop Transformer de tao ban do "tam nhin"
(saliency) cua mo hinh - day la lua chon thay the phu hop hon cho kien truc ViT.

Ho tro ca hai backend:
  - timm (vit_base_patch16_224) - uu tien neu co
  - torchvision (vit_b_16) - fallback

Vi du chay doc lap (test nhanh):
    python -m src.explain.attention_rollout --image path/to/leaf.jpg --checkpoint checkpoints/vit_b16/best.pt
"""
import argparse
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AttentionExtractor:
    """Dang ky hook de lay attention weights (post-softmax) tu tung block cua ViT."""

    def __init__(self, model: torch.nn.Module):
        self.attn_maps = []
        self.handles = []
        self._register_hooks(model)

    def _register_hooks(self, model: torch.nn.Module):
        # timm ViT: model.blocks[i].attn co attribute 'attn_drop' nhan input la attn weights
        # sau softmax. Ta hook vao module Softmax hoac attn_drop tuy phien ban timm.
        found = False
        if hasattr(model, "blocks"):  # timm
            for block in model.blocks:
                attn_module = block.attn
                handle = attn_module.register_forward_hook(self._make_hook())
                self.handles.append(handle)
                found = True

        if not found and hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
            # torchvision ViT
            for layer in model.encoder.layers:
                handle = layer.self_attention.register_forward_hook(self._make_hook_tv())
                self.handles.append(handle)

    def _make_hook(self):
        def hook(module, inp, out):
            # timm >=0.9: attn module co the tra ve tensor hoac tuple; attn weights
            # thuong duoc luu trong module.attn_map neu ton tai (timm ho tro fused attn).
            attn = getattr(module, "attn_map", None)
            if attn is not None:
                self.attn_maps.append(attn.detach())
        return hook

    def _make_hook_tv(self):
        def hook(module, inp, out):
            # torchvision MultiheadAttention voi need_weights=True tra ve (out, weights)
            if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                self.attn_maps.append(out[1].detach())
        return hook

    def clear(self):
        self.attn_maps = []

    def remove(self):
        for h in self.handles:
            h.remove()


def _manual_attention_forward_timm(model, input_tensor):
    """
    Fallback thu cong: mot so ban timm moi khong luu attn_map qua hook module thong
    thuong (dung scaled_dot_product_attention fused, khong lo weights). Trong truong
    hop do, ta patch tam thoi forward cua Attention de tra ve ca weights.
    """
    attn_maps = []
    original_forwards = []

    for block in model.blocks:
        attn = block.attn
        original_forwards.append(attn.forward)

        def make_forward(attn_module):
            def forward(x, attn_mask=None, is_causal=False, **kwargs):
                B, N, C = x.shape
                qkv = attn_module.qkv(x).reshape(
                    B, N, 3, attn_module.num_heads, C // attn_module.num_heads
                ).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                q, k = attn_module.q_norm(q), attn_module.k_norm(k)

                scale = attn_module.scale if hasattr(attn_module, "scale") else \
                    (C // attn_module.num_heads) ** -0.5
                attn_scores = (q @ k.transpose(-2, -1)) * scale
                attn_probs = attn_scores.softmax(dim=-1)
                attn_maps.append(attn_probs.detach())
                attn_probs_dropped = attn_module.attn_drop(attn_probs)

                out = attn_probs_dropped @ v
                out = out.transpose(1, 2).reshape(B, N, C)
                out = attn_module.proj(out)
                out = attn_module.proj_drop(out)
                return out
            return forward

        attn.forward = make_forward(attn)

    with torch.no_grad():
        _ = model(input_tensor)

    for block, orig_fwd in zip(model.blocks, original_forwards):
        block.attn.forward = orig_fwd

    return attn_maps


def rollout(attn_maps: list, discard_ratio: float = 0.1, head_fusion: str = "mean") -> torch.Tensor:
    """
    Tong hop attention qua cac lop theo Attention Rollout:
        A_rollout = normalize( (A_L + I) @ (A_{L-1} + I) @ ... @ (A_1 + I) )
    Cong them ma tran don vi I de mo phong residual connection (moi token cung
    "chu y" den chinh no qua skip connection).

    attn_maps: list cac tensor [B, num_heads, N, N] (mot phan tu / lop Transformer)
    Tra ve: [B, N, N] ma tran attention da rollout.
    """
    result = None
    for attn in attn_maps:
        if head_fusion == "mean":
            attn_fused = attn.mean(dim=1)   # [B, N, N]
        elif head_fusion == "max":
            attn_fused = attn.max(dim=1).values
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion}")

        # Bo qua (discard) cac attention weight nho nhat de giam nhieu
        flat = attn_fused.view(attn_fused.size(0), -1)
        n_discard = int(flat.size(-1) * discard_ratio)
        if n_discard > 0:
            threshold = flat.kthvalue(n_discard, dim=-1).values.unsqueeze(-1)
            attn_fused = torch.where(attn_fused < threshold.unsqueeze(-1),
                                      torch.zeros_like(attn_fused), attn_fused)

        identity = torch.eye(attn_fused.size(-1), device=attn_fused.device).unsqueeze(0)
        attn_aug = attn_fused + identity
        attn_aug = attn_aug / attn_aug.sum(dim=-1, keepdim=True)

        result = attn_aug if result is None else attn_aug @ result

    return result


def compute_attention_rollout(model: torch.nn.Module, image_rgb_uint8: np.ndarray,
                               device, discard_ratio: float = 0.1
                               ) -> Tuple[np.ndarray, int]:
    """
    Tinh Attention Rollout saliency map cho ViT-B/16.

    Tra ve:
        heatmap: mang [H, W] trong [0, 1], cung kich thuoc anh dau vao.
        predicted_class: lop du doan cua mo hinh.
    """
    model.eval()
    img = image_rgb_uint8.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    input_tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    with torch.no_grad():
        logits = model(input_tensor)
    predicted_class = logits.argmax(dim=1).item()

    if hasattr(model, "blocks"):
        attn_maps = _manual_attention_forward_timm(model, input_tensor)
        patch_size = model.patch_embed.patch_size[0] if hasattr(model, "patch_embed") else 16
        num_prefix_tokens = getattr(model, "num_prefix_tokens", 1)  # CLS token (+ distill token neu co)
    else:
        raise NotImplementedError(
            "Attention Rollout thu cong hien chi ho tro timm ViT. "
            "Voi torchvision ViT, dam bao MultiheadAttention duoc goi voi need_weights=True."
        )

    rolled = rollout(attn_maps, discard_ratio=discard_ratio)   # [1, N, N]
    # Lay hang tuong ung voi CLS token (token dau tien) -> muc do chu y cua CLS
    # den tung patch token, day chinh la "vung anh huong den quyet dinh phan loai"
    cls_attention = rolled[0, 0, num_prefix_tokens:]   # bo qua chinh no + cac prefix token

    num_patches = cls_attention.shape[0]
    grid_size = int(num_patches ** 0.5)
    cam = cls_attention.reshape(grid_size, grid_size).cpu().numpy()

    cam = cv2.resize(cam, (image_rgb_uint8.shape[1], image_rgb_uint8.shape[0]))
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    return cam, predicted_class


def overlay_heatmap(image_rgb_uint8: np.ndarray, heatmap: np.ndarray,
                     alpha: float = 0.45) -> np.ndarray:
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heatmap_color + (1 - alpha) * image_rgb_uint8).astype(np.uint8)
    return overlay


if __name__ == "__main__":
    from src.models import build_model
    from src.utils import get_device

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default="attention_rollout_overlay.jpg")
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = build_model("vit_b16", num_classes=len(ckpt["class_to_idx"]), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    image_bgr = cv2.imread(args.image)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (224, 224))

    heatmap, pred_class = compute_attention_rollout(model, image_rgb, device)
    overlay = overlay_heatmap(image_rgb, heatmap)
    cv2.imwrite(args.out, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"Predicted class idx: {pred_class} | Overlay saved to {args.out}")
