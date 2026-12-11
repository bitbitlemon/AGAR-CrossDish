"""EvidentialDetect — subclass of ultralytics Detect.

cv3 cls-branch 输出经 softplus 转为 evidence (≥ 0), 不再是 logits.
Inference 时用 Dirichlet expected prob (alpha/S) 替代 sigmoid.

Stage 2 Phase A scope:
  - 不动 box/dfl branch (cv2 + dfl)
  - 不动 backbone/neck
  - 只动 cls forward + inference 解码

Usage:
    from ultralytics import YOLO
    from evidential_detect import swap_detect_to_evidential
    yolo = YOLO("yolov8s.pt")
    swap_detect_to_evidential(yolo.model)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.head import Detect


class EvidentialDetect(Detect):
    """Detect head with softplus evidence cls-branch (Stage 2 Phase A)."""

    def forward_head(self, x, box_head=None, cls_head=None):
        if box_head is None or cls_head is None:
            return dict()
        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)],
            dim=-1,
        )
        evidence = torch.cat(
            [F.softplus(cls_head[i](x[i])).view(bs, self.nc, -1) for i in range(self.nl)],
            dim=-1,
        )
        return dict(boxes=boxes, scores=evidence, feats=x)

    def _inference(self, x):
        dbox = self._get_decode_boxes(x)
        evidence = x["scores"]
        alpha = evidence + 1.0
        S = alpha.sum(dim=1, keepdim=True)
        prob = alpha / S
        return torch.cat((dbox, prob), 1)


def swap_detect_to_evidential(yolo_model: nn.Module) -> nn.Module:
    """In-place swap Detect -> EvidentialDetect by re-classing.

    避免重建 cv3 时 legacy=True/False 结构不匹配 (yolov8s.pt 的 cv3 是
    单层 Conv, ultralytics 8.4.x 默认 legacy=False 重建会变嵌套 DWConv).
    直接改 __class__ 保留所有 nn.Module state, 只换 method 解析路径.
    """
    idx_last = len(yolo_model.model) - 1
    detect_old = yolo_model.model[idx_last]
    assert isinstance(detect_old, Detect), f"last layer is {type(detect_old)}, not Detect"
    detect_old.__class__ = EvidentialDetect
    return yolo_model


from ultralytics.nn.tasks import DetectionModel


class EvidentialDetectionModel(DetectionModel):
    """DetectionModel whose criterion is the soft-target EDL loss.

    init_criterion is a real (picklable) method, and config lives in picklable
    class/instance attrs -- NOT a local closure. This is what lets ModelEMA
    deepcopy + checkpoint save() work (the closure version crashed torch.save).
    """

    _edl_mode = "soft_kl"
    _edl_T_warm = 10

    def init_criterion(self):
        from v8_edl_loss import v8EvidentialDetectionLoss
        return v8EvidentialDetectionLoss(self, T_warm=self._edl_T_warm, edl_mode=self._edl_mode)


def make_evidential_model(model, edl_mode="soft_kl", edl_T_warm=10):
    """In-place: swap head -> EvidentialDetect and re-class -> EvidentialDetectionModel."""
    swap_detect_to_evidential(model)
    model.__class__ = EvidentialDetectionModel
    model._edl_mode = edl_mode
    model._edl_T_warm = edl_T_warm
    return model


class IBN(nn.Module):
    """IBN-a block (Pan, ECCV 2018): split channels -> InstanceNorm half + BatchNorm half.

    IN removes appearance/domain variance (helps cross-domain), BN preserves
    discriminative content. Drop-in replacement for a BatchNorm2d of `planes`
    channels. BN-half is initialised from the original BN (weights/stats copied),
    IN-half starts fresh.
    """

    def __init__(self, planes, ratio=0.5):
        super().__init__()
        self.half = int(planes * ratio)
        self.IN = nn.InstanceNorm2d(self.half, affine=True)
        self.BN = nn.BatchNorm2d(planes - self.half)

    def forward(self, x):
        a, b = torch.split(x, [self.half, x.shape[1] - self.half], dim=1)
        return torch.cat((self.IN(a.contiguous()), self.BN(b.contiguous())), dim=1)


def _bn_to_ibn(bn, ratio=0.5):
    """Build an IBN from an existing BatchNorm2d, copying BN-half affine + running stats."""
    planes = bn.num_features
    ibn = IBN(planes, ratio=ratio)
    h = ibn.half
    with torch.no_grad():
        # BN-half keeps the original BN params/stats for the LAST (planes-h) channels
        ibn.BN.weight.copy_(bn.weight[h:])
        ibn.BN.bias.copy_(bn.bias[h:])
        ibn.BN.running_mean.copy_(bn.running_mean[h:])
        ibn.BN.running_var.copy_(bn.running_var[h:])
        # IN-half: init affine from BN's first-h channels (reasonable warm start)
        if ibn.IN.weight is not None:
            ibn.IN.weight.copy_(bn.weight[:h])
            ibn.IN.bias.copy_(bn.bias[:h])
    return ibn


def inject_ibn(yolo_model, layer_indices=(1, 2, 3, 4), ratio=0.5):
    """In-place: replace every BatchNorm2d inside backbone layers `layer_indices`
    with an IBN block. Preserves pretrained conv weights (only norm is swapped).
    """
    n = 0
    for idx in layer_indices:
        layer = yolo_model.model[idx]
        for name, mod in layer.named_modules():
            for child_name, child in mod.named_children():
                if isinstance(child, nn.BatchNorm2d):
                    setattr(mod, child_name, _bn_to_ibn(child, ratio=ratio))
                    n += 1
    print(f"[IBN] injected {n} IBN blocks into backbone layers {layer_indices} (ratio={ratio})")
    return yolo_model


if __name__ == "__main__":
    from ultralytics import YOLO

    yolo = YOLO("yolov8s.pt")
    print(f"before swap: type(last) = {type(yolo.model.model[-1]).__name__}")
    swap_detect_to_evidential(yolo.model)
    print(f"after swap : type(last) = {type(yolo.model.model[-1]).__name__}")

    yolo.model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = yolo.model(x)
    if isinstance(out, tuple):
        y, preds = out
    else:
        y = out
    print(f"OK forward inference shape={y.shape if hasattr(y, 'shape') else 'multi'}")
    print(f"  nc={yolo.model.model[-1].nc} should output 4(box)+5(prob)=9 cls dims")
