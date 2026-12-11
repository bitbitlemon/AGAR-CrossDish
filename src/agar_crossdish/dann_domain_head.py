"""Domain classifier head with evidence-weighted DANN loss.

L_DI^evi = E_x [ u(x) * L_DANN(x) ]   (v1 soft weighting)

Domain binary: 0=source (in-domain), 1=target (lower-resolution holdout).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from grl import grad_reverse


class DomainHead(nn.Module):
    """Lightweight 1x1 conv -> GAP -> 2-class domain logits."""

    def __init__(self, ch: int, hidden: int = 256):
        super().__init__()
        self.cv1 = nn.Conv2d(ch, hidden, 1)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.cv2 = nn.Conv2d(hidden, hidden, 1)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(hidden, 2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.cv1(feat)))
        x = self.act(self.bn2(self.cv2(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def evidence_weighted_dann_loss(
    feat: torch.Tensor,
    domain_labels: torch.Tensor,
    domain_head: DomainHead,
    uncertainty_map: torch.Tensor,
    grl_beta: float,
    use_evidence_weight: bool,
) -> torch.Tensor:
    """Compute L_DI^evi.

    Args:
        feat: backbone feature [B,C,H,W]
        domain_labels: [B] long, 0=source 1=target
        uncertainty_map: u(x) from EDL head [B,1,H',W'] (downsampled, image-level avg ok)
        grl_beta: GRL alpha (Ganin schedule)
        use_evidence_weight: warm-up flag. False = pure DANN; True = u(x) weighted.
    """
    rev = grad_reverse(feat, alpha=grl_beta)
    logits = domain_head(rev)
    ce = F.cross_entropy(logits, domain_labels, reduction="none")
    if use_evidence_weight:
        u_img = uncertainty_map.mean(dim=(1, 2, 3))
        if u_img.shape[0] != ce.shape[0]:
            u_img = u_img.expand(ce.shape[0])
        loss = (u_img * ce).mean()
    else:
        loss = ce.mean()
    return loss


if __name__ == "__main__":
    feat = torch.randn(4, 128, 16, 16, requires_grad=True)
    head = DomainHead(ch=128)
    labels = torch.tensor([0, 0, 1, 1])
    u = torch.rand(4, 1, 16, 16) * 0.5 + 0.25
    loss_warmup = evidence_weighted_dann_loss(feat, labels, head, u, grl_beta=0.5, use_evidence_weight=False)
    loss_weighted = evidence_weighted_dann_loss(feat, labels, head, u, grl_beta=0.5, use_evidence_weight=True)
    loss_weighted.backward()
    print(f"OK warmup={loss_warmup.item():.4f} weighted={loss_weighted.item():.4f} grad ok")
