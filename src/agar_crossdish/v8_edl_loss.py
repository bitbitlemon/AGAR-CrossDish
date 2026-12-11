"""v8EvidentialDetectionLoss — subclass v8DetectionLoss, cls loss = soft-target EDL.

Stage 2 §6 方案 A:
  - assigner 用 Dirichlet expected prob (alpha/S) 替代 sigmoid(logits) 作 alignment score
  - cls loss = (target - p)^2 + p(1-p)/(S+1) + lambda_t * KL(D(alpha~) || D(1))
    其中 alpha~ = target + (1-target)*alpha  (soft target 扩展)
  - lambda_t = min(1, epoch / T_warm), T_warm=10

box/dfl loss 完全复用 v8DetectionLoss.bbox_loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.ops import xywh2xyxy


class v8EvidentialDetectionLoss(v8DetectionLoss):
    """Soft-target EDL cls loss + ultralytics box/dfl loss."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2=None, T_warm: int = 10, edl_mode: str = "soft_kl"):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        assert edl_mode in ("soft_kl", "mse_only"), edl_mode
        self.K = self.nc
        self.T_warm = T_warm
        self.edl_mode = edl_mode  # soft_kl=scheme A (default), mse_only=scheme C ablation
        self.epoch_ref = [0]

    def set_epoch(self, ep: int):
        self.epoch_ref[0] = int(ep)

    def _lambda_t(self) -> float:
        return min(1.0, self.epoch_ref[0] / max(self.T_warm, 1))

    def get_assigned_targets_and_loss(self, preds, batch):
        loss = torch.zeros(3, device=self.device)
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_evidence = preds["scores"].permute(0, 2, 1).contiguous()
        # Dirichlet expected probability (replaces sigmoid in v8DetectionLoss)
        alpha_all = pred_evidence + 1.0
        S_all = alpha_all.sum(-1, keepdim=True)
        prob_all = alpha_all / S_all

        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_evidence.dtype
        bs = pred_evidence.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat(
            (batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1
        )
        targets = self.preprocess(targets.to(self.device), bs, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            prob_all.detach(),  # CHANGED: prob instead of sigmoid(logits)
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # ----- EDL cls loss (soft target, §6 方案 A) -----
        alpha = pred_evidence + 1.0
        S = alpha.sum(-1, keepdim=True)
        p = alpha / S
        # MSE part (soft target compatible)
        A = ((target_scores - p) ** 2).sum(-1)
        B = (p * (1.0 - p) / (S + 1.0)).sum(-1)
        # KL part: alpha_tilde = target + (1-target)*alpha (Sensoy 2018 extended to soft)
        alpha_tilde = target_scores + (1.0 - target_scores) * alpha
        S_tilde = alpha_tilde.sum(-1, keepdim=True)
        eps = 1e-8
        kl = (
            torch.lgamma(S_tilde.squeeze(-1) + eps)
            - torch.lgamma(torch.tensor(float(self.K), device=self.device))
            - torch.lgamma(alpha_tilde + eps).sum(-1)
            + (
                (alpha_tilde - 1.0)
                * (torch.digamma(alpha_tilde + eps) - torch.digamma(S_tilde + eps))
            ).sum(-1)
        )
        lam_t = self._lambda_t()
        if self.edl_mode == "mse_only":  # scheme C: drop KL regularizer
            edl_per_anchor = A + B
        else:  # scheme A: soft-target EDL MSE + KL
            edl_per_anchor = A + B + lam_t * kl
        # Sum EDL cls loss over ALL anchors (incl. background, target=0).
        # FIX(2026-06-15): the old code multiplied by w=target_scores.sum(-1),
        # which is 0 for background anchors -> they got ZERO cls gradient, so the
        # detector never learned to suppress false positives and in-domain mAP50
        # collapsed to ~0.56 (vs AugOnly 0.94). Standard v8 BCE penalises every
        # anchor (background target=0). EDL MSE term A=sum((target-p)^2) already
        # handles background (drives p->0), so just sum over all anchors and
        # normalise by target_scores_sum (same normaliser as v8DetectionLoss).
        loss[1] = edl_per_anchor.sum() / target_scores_sum

        # ----- box / dfl loss (unchanged) -----
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )


def attach_edl_loss(yolo_model: nn.Module, T_warm: int = 10, edl_mode: str = "soft_kl") -> v8EvidentialDetectionLoss:
    """Override model.init_criterion to return v8EvidentialDetectionLoss."""
    crit = v8EvidentialDetectionLoss(yolo_model, T_warm=T_warm, edl_mode=edl_mode)
    yolo_model.criterion = crit
    yolo_model.init_criterion = lambda: crit
    return crit


if __name__ == "__main__":
    from ultralytics import YOLO
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evidential_detect import swap_detect_to_evidential

    yolo = YOLO("yolov8s.pt")
    swap_detect_to_evidential(yolo.model)
    crit = attach_edl_loss(yolo.model, T_warm=10)
    print(f"OK loss attached: {type(crit).__name__}")
    print(f"   K={crit.K} T_warm={crit.T_warm} lambda@ep0={crit._lambda_t():.3f}")
    crit.set_epoch(5)
    print(f"   lambda@ep5={crit._lambda_t():.3f}")
    crit.set_epoch(10)
    print(f"   lambda@ep10={crit._lambda_t():.3f}")
