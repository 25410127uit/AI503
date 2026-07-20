"""
Ham loss dung de xu ly mat can bang lop:
  - FocalLoss: giam trong so cho cac mau de (da phan loai dung), tap trung vao mau kho.
  - class_weights_from_counts: tinh trong so lop tu so luong anh/lop (dung cho CrossEntropy
    khi khong dung focal loss).
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) cho bai toan phan loai da lop.

    L = - alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: he so lam giam trong so cho mau de (mau da duoc phan loai tot).
        alpha: tensor trong so cho tung lop (shape [num_classes]) hoac None.
        label_smoothing: ap dung label smoothing truoc khi tinh focal term.
        reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None,
                 label_smoothing: float = 0.0, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.register_buffer("alpha", alpha if alpha is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[-1]
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        if self.label_smoothing > 0:
            with torch.no_grad():
                true_dist = torch.full_like(log_probs, self.label_smoothing / (num_classes - 1))
                true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        else:
            true_dist = F.one_hot(targets, num_classes).float()

        pt = (probs * true_dist).sum(dim=-1).clamp(min=1e-8)
        focal_term = (1.0 - pt) ** self.gamma

        ce = -(true_dist * log_probs).sum(dim=-1)

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * focal_term * ce
        else:
            loss = focal_term * ce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def class_weights_from_counts(class_counts: torch.Tensor, mode: str = "inverse") -> torch.Tensor:
    """
    Tinh trong so lop tu so luong mau moi lop, dung cho CrossEntropyLoss(weight=...)
    hoac lam alpha cho FocalLoss.

    mode:
      - 'inverse'      : w_c = 1 / n_c, chuan hoa ve trung binh = 1
      - 'inverse_sqrt' : w_c = 1 / sqrt(n_c), giam do "gay gat" so voi inverse thuan
      - 'effective_num' : theo Cui et al. 2019 (Class-Balanced Loss), beta = 0.999
    """
    class_counts = class_counts.float().clamp(min=1)

    if mode == "inverse":
        weights = 1.0 / class_counts
    elif mode == "inverse_sqrt":
        weights = 1.0 / torch.sqrt(class_counts)
    elif mode == "effective_num":
        beta = 0.999
        effective_num = 1.0 - torch.pow(beta, class_counts)
        weights = (1.0 - beta) / effective_num
    else:
        raise ValueError(f"Unknown mode: {mode}")

    weights = weights / weights.mean()
    return weights
