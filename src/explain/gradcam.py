"""
Grad-CAM (Selvaraju et al., 2017) cho cac kien truc dang CNN co feature map
khong gian dang luoi: cnn_baseline, resnet50, efficientnet_b0.

KHONG dung module nay cho ViT-B/16 - Transformer khong co feature map khong gian
dang CNN, ap dung Grad-CAM truc tiep se cho ket qua khong co y nghia. Dung
src/explain/attention_rollout.py cho ViT.
"""
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class _GradCAMHooks:
    """Dang ky forward/backward hook de lay activation va gradient cua target layer."""

    def __init__(self, target_layer: torch.nn.Module):
        self.activations = None
        self.gradients = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def remove(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def preprocess_image(image_rgb_uint8: np.ndarray) -> torch.Tensor:
    """image_rgb_uint8: HWC uint8 -> tensor [1,3,H,W] da normalize theo ImageNet."""
    img = image_rgb_uint8.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor


def compute_gradcam(model: torch.nn.Module, target_layer: torch.nn.Module,
                     image_rgb_uint8: np.ndarray, device, target_class: Optional[int] = None
                     ) -> Tuple[np.ndarray, int]:
    """
    Tinh Grad-CAM heatmap cho mot anh don.

    Tra ve:
        heatmap: mang [H, W] gia tri trong [0, 1], cung kich thuoc voi anh dau vao.
        predicted_class: lop du doan (neu target_class=None thi day chinh la lop
                          duoc dung de tinh Grad-CAM).
    """
    model.eval()
    hooks = _GradCAMHooks(target_layer)

    input_tensor = preprocess_image(image_rgb_uint8).to(device)
    input_tensor.requires_grad_(True)

    logits = model(input_tensor)
    predicted_class = logits.argmax(dim=1).item()
    class_for_cam = target_class if target_class is not None else predicted_class

    model.zero_grad(set_to_none=True)
    score = logits[0, class_for_cam]
    score.backward()

    activations = hooks.activations[0]      # [C, h, w]
    gradients = hooks.gradients[0]           # [C, h, w]
    hooks.remove()

    weights = gradients.mean(dim=(1, 2))     # Global Average Pooling cua gradient -> [C]
    cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
    for c, w in enumerate(weights):
        cam += w * activations[c]

    cam = F.relu(cam)
    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (image_rgb_uint8.shape[1], image_rgb_uint8.shape[0]))

    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    return cam, predicted_class


def overlay_heatmap(image_rgb_uint8: np.ndarray, heatmap: np.ndarray,
                     alpha: float = 0.45) -> np.ndarray:
    """Chong heatmap (jet colormap) len anh goc, tra ve anh RGB uint8."""
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (alpha * heatmap_color + (1 - alpha) * image_rgb_uint8).astype(np.uint8)
    return overlay
