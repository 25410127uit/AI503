"""
Dinh nghia va khoi tao 4 kien truc mo hinh dung trong de tai:
  - cnn_baseline   : CNN don gian huan luyen tu dau (khong pretrained)
  - resnet50       : Transfer learning tu ImageNet
  - efficientnet_b0: Transfer learning tu ImageNet (nhe hon ResNet50)
  - vit_b16        : Vision Transformer (patch 16), transfer learning

Tat ca deu tra ve logits [batch, num_classes]. Cac ham gradcam_target_layer() va
is_transformer() giup module explain/ chon dung ky thuat truc quan hoa (Grad-CAM
cho CNN-based, Attention Rollout cho ViT).
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False


class CNNBaseline(nn.Module):
    """CNN nong tu dau: 4 khoi conv-bn-relu-pool + classifier. Dung lam baseline
    de so sanh voi cac mo hinh transfer learning / ViT."""

    def __init__(self, num_classes: int, in_channels: int = 3):
        super().__init__()

        def conv_block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(in_channels, 32),   # 224 -> 112
            conv_block(32, 64),            # 112 -> 56
            conv_block(64, 128),           # 56  -> 28
            conv_block(128, 256),          # 28  -> 14
        )
        # Layer cuoi cung duoc dat ten rieng de Grad-CAM de dang lay feature map
        # inplace=False la bat buoc: Grad-CAM dang ky backward hook truc tiep len
        # layer nay (xem get_gradcam_target_layer); ReLU(inplace=True) lam thay doi
        # tensor tai cho, xung dot voi custom autograd Function do backward hook tao ra
        # ("Output of BackwardHookFunction is a view and is being modified inplace").
        self.last_conv = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.last_conv(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def build_model(model_type: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Factory tao mo hinh theo ten trong config.yaml (models[i].type)."""

    if model_type == "cnn_baseline":
        return CNNBaseline(num_classes=num_classes)

    if model_type == "resnet50":
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_type == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if model_type == "vit_b16":
        if _HAS_TIMM:
            model = timm.create_model("vit_base_patch16_224", pretrained=pretrained,
                                       num_classes=num_classes)
        else:
            weights = tv_models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
            model = tv_models.vit_b_16(weights=weights)
            model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model

    raise ValueError(f"Model type khong ho tro: {model_type}")


def is_transformer(model_type: str) -> bool:
    return model_type == "vit_b16"


def get_gradcam_target_layer(model: nn.Module, model_type: str):
    """
    Tra ve layer (feature map co chieu khong gian) dung lam target cho Grad-CAM.
    Chi ap dung cho kien truc dang CNN (co feature map dang luoi H x W).
    KHONG dung cho ViT (khong co feature map khong gian dang CNN) -> dung
    Attention Rollout thay the (xem src/explain/attention_rollout.py).
    """
    if model_type == "cnn_baseline":
        return model.last_conv[-1]
    if model_type == "resnet50":
        return model.layer4[-1]
    if model_type == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(
        f"'{model_type}' khong co feature map dang CNN phu hop cho Grad-CAM. "
        "Dung Attention Rollout cho Vision Transformer."
    )
