"""
Unit test cho src/models.py: kiem tra moi kien truc tra ve dung shape logits,
va cac ham tien ich (is_transformer, get_gradcam_target_layer) hoat dong dung.
Chi test voi pretrained=False de khong can tai trong so ImageNet qua mang.
"""
import torch
import pytest

from src.models import build_model, is_transformer, get_gradcam_target_layer, CNNBaseline

NUM_CLASSES = 5
BATCH = 2
IMG_SIZE = 224


@pytest.mark.parametrize("model_type", ["cnn_baseline", "resnet50", "efficientnet_b0", "vit_b16"])
def test_build_model_forward_pass_shape(model_type):
    """Moi kien truc phai nhan anh [B,3,224,224] va tra ve logits [B, num_classes]."""
    model = build_model(model_type, num_classes=NUM_CLASSES, pretrained=False)
    model.eval()
    x = torch.randn(BATCH, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (BATCH, NUM_CLASSES)
    assert torch.isfinite(out).all()


def test_build_model_unknown_type_raises():
    with pytest.raises(ValueError):
        build_model("khong_ton_tai", num_classes=NUM_CLASSES)


@pytest.mark.parametrize("model_type,expected", [
    ("cnn_baseline", False),
    ("resnet50", False),
    ("efficientnet_b0", False),
    ("vit_b16", True),
])
def test_is_transformer_flags_only_vit(model_type, expected):
    assert is_transformer(model_type) == expected


@pytest.mark.parametrize("model_type", ["cnn_baseline", "resnet50", "efficientnet_b0"])
def test_gradcam_target_layer_exists_for_cnn_architectures(model_type):
    """3 kien truc dang CNN phai tra ve mot nn.Module lam target layer cho Grad-CAM."""
    model = build_model(model_type, num_classes=NUM_CLASSES, pretrained=False)
    layer = get_gradcam_target_layer(model, model_type)
    assert isinstance(layer, torch.nn.Module)


def test_gradcam_target_layer_raises_for_vit():
    """ViT khong co feature map dang luoi -> phai bao loi ro rang thay vi tra ve sai."""
    model = build_model("vit_b16", num_classes=NUM_CLASSES, pretrained=False)
    with pytest.raises(ValueError):
        get_gradcam_target_layer(model, "vit_b16")


def test_cnn_baseline_last_conv_relu_not_inplace():
    """Regression test: ReLU(inplace=True) o last_conv se gay loi voi Grad-CAM backward
    hook (da phat hien va sua trong qua trinh smoke-test). Dam bao khong bi thut lui."""
    model = CNNBaseline(num_classes=NUM_CLASSES)
    last_relu = model.last_conv[-1]
    assert isinstance(last_relu, torch.nn.ReLU)
    assert last_relu.inplace is False


def test_cnn_baseline_gradcam_backward_hook_does_not_crash():
    """Regression test end-to-end: dang ky backward hook tren last_conv va chay
    backward khong duoc gay RuntimeError (bug da gap va sua truoc do)."""
    model = build_model("cnn_baseline", num_classes=NUM_CLASSES, pretrained=False)
    model.eval()
    layer = get_gradcam_target_layer(model, "cnn_baseline")

    activations = {}

    def fwd_hook(module, inp, out):
        activations["value"] = out

    def bwd_hook(module, grad_in, grad_out):
        pass

    layer.register_forward_hook(fwd_hook)
    layer.register_full_backward_hook(bwd_hook)

    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, requires_grad=True)
    out = model(x)
    out[0, 0].backward()  # khong duoc raise RuntimeError
    assert "value" in activations
