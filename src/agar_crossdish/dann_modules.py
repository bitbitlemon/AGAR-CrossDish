"""DANN building blocks for Phase B (DANN-into-backbone) of the AGAR
domain-invariant evidential colony detector.

These pieces are framework-agnostic (pure torch) so they can be unit-tested
without ultralytics. The trainer/model integration lives in dann_trainer.py.

Design ref: docs/stage2_design.md §5 + method_draft_v1.md §2.2
- GRL: gradient reversal (Ganin 2015). beta schedule 2/(1+e^{-10p})-1.
- DomainHead: conv->GAP->MLP->1 logit domain classifier on a backbone feature.
- evidence-weighted DANN (method §2.2): after warm-up, weight each source
  sample's adversarial loss by image-level uncertainty u=K/S (high u =
  domain-ambiguous = push harder). Target samples weight 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, beta):
        ctx.beta = beta
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.beta, None


def grad_reverse(x, beta=1.0):
    return _GradReverse.apply(x, beta)


def grl_beta(epoch, total_epochs, gamma=10.0):
    """Ganin GRL schedule: 0 -> 1 over training. p = epoch/total."""
    p = min(max(epoch / max(total_epochs, 1), 0.0), 1.0)
    return float(2.0 / (1.0 + torch.exp(torch.tensor(-gamma * p))) - 1.0)


class DomainHead(nn.Module):
    """Domain classifier on a single backbone feature map.

    conv(C->mid) -> BN -> ReLU -> GAP -> FC(mid->mid) -> ReLU -> FC(mid->1).
    Returns per-image logit (B,) for binary domain BCE.
    """

    def __init__(self, in_ch, mid=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(mid, mid),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(mid, 1),
        )

    def forward(self, feat, beta=1.0):
        x = grad_reverse(feat, beta)
        x = self.conv(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)  # (B, mid)
        return self.fc(x).squeeze(1)  # (B,)


def dann_bce_loss(src_logit, tgt_logit, src_weight=None):
    """Binary domain BCE. source label 0, target label 1.

    src_weight: optional (B_s,) per-source-sample weights (evidence weighting),
    normalized to mean 1 so the loss scale stays comparable across epochs.
    """
    src_t = torch.zeros_like(src_logit)
    tgt_t = torch.ones_like(tgt_logit)
    ls = F.binary_cross_entropy_with_logits(src_logit, src_t, reduction="none")
    lt = F.binary_cross_entropy_with_logits(tgt_logit, tgt_t, reduction="none")
    if src_weight is not None:
        w = src_weight / (src_weight.mean() + 1e-6)
        ls = ls * w
    return ls.mean() + lt.mean()


def image_uncertainty_from_evidence(evidence, nc):
    """u = K / S per anchor, mean over anchors -> (B,) image-level uncertainty.

    evidence: (B, nc, num_anchors) softplus evidence from EvidentialDetect head.
    """
    alpha = evidence + 1.0
    S = alpha.sum(dim=1)            # (B, num_anchors)
    u = nc / (S + 1e-9)            # (B, num_anchors)
    return u.mean(dim=1)           # (B,)
