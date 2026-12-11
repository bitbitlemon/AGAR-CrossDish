"""Gradient Reversal Layer (Ganin 2015) + schedule helpers."""
import math
import torch
from torch.autograd import Function


class _GRL(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out):
        return -ctx.alpha * grad_out, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GRL.apply(x, alpha)


def grl_schedule(epoch: int, total_epochs: int, gamma: float = 10.0) -> float:
    """Ganin schedule: beta = 2/(1+exp(-gamma*p)) - 1, p in [0,1]."""
    p = min(max(epoch / max(total_epochs, 1), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0


if __name__ == "__main__":
    x = torch.randn(4, 16, requires_grad=True)
    y = grad_reverse(x, alpha=0.7).sum()
    y.backward()
    assert torch.allclose(x.grad, -0.7 * torch.ones_like(x))
    print(f"OK GRL backward sign-flipped. schedule(0/100)={grl_schedule(0,100):.4f} "
          f"schedule(50/100)={grl_schedule(50,100):.4f} schedule(100/100)={grl_schedule(100,100):.4f}")
