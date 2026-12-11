"""Dirichlet Evidential Head for YOLOv8 detection.

Replaces standard cls-head (BCE on K logits) with K-evidence head:
    e_k = softplus(conv(feat))   ->  alpha_k = e_k + 1
    p_hat_k = alpha_k / S        ->  u(x) = K / S

Compatible with ultralytics anchor-free + DFL box-head (we only swap cls-branch).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialClsHead(nn.Module):
    """Per-box K-evidence head (softplus). Drop-in for YOLOv8 cls-branch.

    Args:
        ch: input channel
        nc: num classes (K). AGAR=5 (E.coli/P.aeruginosa/C.albicans/S.aureus/B.subtilis)
        c2: hidden channel (default 256)
    """

    def __init__(self, ch: int, nc: int = 5, c2: int = 256):
        super().__init__()
        self.nc = nc
        self.cv1 = nn.Conv2d(ch, c2, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(c2)
        self.cv2 = nn.Conv2d(c2, c2, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.evidence = nn.Conv2d(c2, nc, 1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.cv1(x)))
        x = self.act(self.bn2(self.cv2(x)))
        e = F.softplus(self.evidence(x))
        return e

    @staticmethod
    def alpha(evidence: torch.Tensor) -> torch.Tensor:
        return evidence + 1.0

    @staticmethod
    def uncertainty(alpha: torch.Tensor, K: int) -> torch.Tensor:
        S = alpha.sum(dim=1, keepdim=True)
        return K / S

    @staticmethod
    def prob(alpha: torch.Tensor) -> torch.Tensor:
        S = alpha.sum(dim=1, keepdim=True)
        return alpha / S


if __name__ == "__main__":
    h = EvidentialClsHead(ch=128, nc=5)
    x = torch.randn(2, 128, 32, 32)
    e = h(x)
    a = EvidentialClsHead.alpha(e)
    u = EvidentialClsHead.uncertainty(a, K=5)
    p = EvidentialClsHead.prob(a)
    assert e.shape == (2, 5, 32, 32), e.shape
    assert u.shape == (2, 1, 32, 32), u.shape
    assert torch.allclose(p.sum(dim=1), torch.ones_like(p[:, 0]), atol=1e-5)
    print(f"OK shapes={e.shape} u_mean={u.mean():.4f} (should be ~1.0 for uniform init)")
