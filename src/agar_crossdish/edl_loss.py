"""EDL Type-II MLE loss (Sensoy 2018).

L_EDL = sum_k [ (y_k - p_k)^2 + p_k(1-p_k)/(S+1) ]  + lambda_t * KL[D(alpha|x) || D(1)]

Note: For YOLOv8 cls-branch, we apply only to **positive (assigned) anchors**
to avoid trivial uniform background pulling. Assignment is done by the task-aligned
assigner upstream — here we accept (alpha, target_onehot) post-assignment.
"""
import torch
import torch.nn.functional as F


def edl_mse_kl_loss(
    alpha: torch.Tensor,
    target_onehot: torch.Tensor,
    lambda_t: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """alpha: [N, K], target_onehot: [N, K] (one-hot).

    Returns scalar mean loss.
    """
    K = alpha.size(-1)
    S = alpha.sum(dim=-1, keepdim=True)
    p = alpha / S
    A = ((target_onehot - p) ** 2).sum(dim=-1)
    B = (p * (1.0 - p) / (S + 1.0)).sum(dim=-1)
    alpha_tilde = target_onehot + (1.0 - target_onehot) * alpha
    S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
    kl = (
        torch.lgamma(S_tilde.squeeze(-1) + eps)
        - torch.lgamma(torch.tensor(float(K)))
        - torch.lgamma(alpha_tilde + eps).sum(dim=-1)
        + (
            (alpha_tilde - 1.0)
            * (torch.digamma(alpha_tilde + eps) - torch.digamma(S_tilde + eps))
        ).sum(dim=-1)
    )
    return (A + B + lambda_t * kl).mean()


def lambda_warmup(epoch: int, T_warm: int = 10) -> float:
    return min(1.0, epoch / max(T_warm, 1))


if __name__ == "__main__":
    K = 5
    N = 32
    e = F.softplus(torch.randn(N, K))
    alpha = e + 1
    y = F.one_hot(torch.randint(0, K, (N,)), num_classes=K).float()
    L0 = edl_mse_kl_loss(alpha, y, lambda_t=lambda_warmup(0))
    L5 = edl_mse_kl_loss(alpha, y, lambda_t=lambda_warmup(5))
    L20 = edl_mse_kl_loss(alpha, y, lambda_t=lambda_warmup(20))
    print(f"OK L@ep0={L0.item():.4f} L@ep5={L5.item():.4f} L@ep20={L20.item():.4f} (lambda 0/0.5/1.0)")
