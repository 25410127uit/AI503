"""
Unit test cho src/losses.py: kiem tra FocalLoss va class_weights_from_counts
co dung shape, dung khoang gia tri, va dung tinh chat toan hoc ky vong.
"""
import torch
import pytest

from src.losses import FocalLoss, class_weights_from_counts


def test_focal_loss_output_shape_and_positivity():
    """Loss phai la scalar khong am voi reduction='mean'."""
    torch.manual_seed(0)
    logits = torch.randn(8, 5)
    targets = torch.randint(0, 5, (8,))
    criterion = FocalLoss(gamma=2.0)
    loss = criterion(logits, targets)
    assert loss.dim() == 0
    assert loss.item() >= 0


def test_focal_loss_none_reduction_matches_batch_size():
    logits = torch.randn(6, 3)
    targets = torch.randint(0, 3, (6,))
    criterion = FocalLoss(gamma=2.0, reduction="none")
    loss = criterion(logits, targets)
    assert loss.shape == (6,)
    assert (loss >= 0).all()


def test_focal_loss_perfect_prediction_gives_near_zero_loss():
    """Khi mo hinh du doan gan hoan hao (logit rat lon cho lop dung), loss phai gan 0."""
    num_classes = 4
    targets = torch.tensor([0, 1, 2, 3])
    logits = torch.full((4, num_classes), -20.0)
    logits[torch.arange(4), targets] = 20.0
    criterion = FocalLoss(gamma=2.0)
    loss = criterion(logits, targets)
    assert loss.item() < 1e-3


def test_focal_loss_higher_gamma_downweights_easy_examples_more():
    """Voi mau de (du doan gan dung), gamma cao hon phai cho loss thap hon hoac bang
    (vi (1-pt)^gamma giam nhanh hon khi pt lon)."""
    targets = torch.tensor([0, 0, 0, 0])
    logits = torch.tensor([[5.0, 0.0], [5.0, 0.0], [5.0, 0.0], [5.0, 0.0]])
    loss_gamma0 = FocalLoss(gamma=0.0)(logits, targets)
    loss_gamma2 = FocalLoss(gamma=2.0)(logits, targets)
    assert loss_gamma2.item() <= loss_gamma0.item()


def test_focal_loss_with_alpha_weighting():
    """Alpha phai nhan truc tiep vao loss cua tung mau theo class tuong ung."""
    targets = torch.tensor([0, 1])
    logits = torch.randn(2, 2)
    alpha = torch.tensor([2.0, 0.5])

    criterion_weighted = FocalLoss(gamma=0.0, alpha=alpha, reduction="none")
    criterion_unweighted = FocalLoss(gamma=0.0, alpha=None, reduction="none")

    loss_weighted = criterion_weighted(logits, targets)
    loss_unweighted = criterion_unweighted(logits, targets)

    # loss_weighted[i] phai xap xi alpha[targets[i]] * loss_unweighted[i]
    expected = alpha[targets] * loss_unweighted
    assert torch.allclose(loss_weighted, expected, atol=1e-5)


@pytest.mark.parametrize("mode", ["inverse", "inverse_sqrt", "effective_num"])
def test_class_weights_rarer_class_gets_higher_weight(mode):
    """Lop hiem (it mau) phai co trong so CAO HON lop pho bien, voi ca 3 mode."""
    counts = torch.tensor([1000.0, 100.0, 10.0])
    weights = class_weights_from_counts(counts, mode=mode)
    assert weights.shape == (3,)
    # trong so phai giam dan khi so luong mau tang dan
    assert weights[2] > weights[1] > weights[0]


def test_class_weights_mean_normalized_to_one():
    """Trong so sau chuan hoa phai co trung binh xap xi 1 (dung de scale loss on dinh)."""
    counts = torch.tensor([50.0, 200.0, 800.0, 5.0])
    weights = class_weights_from_counts(counts, mode="inverse")
    assert torch.isclose(weights.mean(), torch.tensor(1.0), atol=1e-5)


def test_class_weights_handles_zero_count_without_crashing():
    """Lop co 0 mau (edge case) khong duoc gay chia cho 0 / NaN."""
    counts = torch.tensor([100.0, 0.0, 50.0])
    weights = class_weights_from_counts(counts, mode="inverse")
    assert torch.isfinite(weights).all()


def test_class_weights_invalid_mode_raises():
    with pytest.raises(ValueError):
        class_weights_from_counts(torch.tensor([1.0, 2.0]), mode="khong_ton_tai")
