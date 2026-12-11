"""DANNDetectionTrainer — REAL DANN-into-backbone for the AGAR domain-invariant
colony detector (Phase B, main contribution).

Why this exists
---------------
The earlier "Ours-Minimal" trained a domain head on a SIDE optimizer over
*detached* features (`p3.detach()`), so the adversarial gradient never reached
the YOLO backbone. Its cross-domain "+5pt" was therefore training variance, not
domain adaptation. This module makes the GRL gradient actually flow into the
shared backbone:

  total_loss = det_loss + lam * L_dann
  L_dann = BCE(domain_head(GRL(feat_src)), 0) + BCE(domain_head(GRL(feat_tgt)), 1)

GRL reverses the gradient on its way into the backbone, so the backbone is
pushed to produce domain-INDISTINGUISHABLE features while the domain head tries
to tell source/target apart. Standard Ganin (2015) DANN, applied to the deepest
backbone feature (SPPF / P5).

No EDL here — pure DANN (per direction decision: DI is the main contribution,
UQ demoted to a lightweight secondary analysis).

Integration notes (ultralytics 8.4.65)
--------------------------------------
- DetectionModel.loss(batch, preds=None) calls self.forward(img) when preds is
  None; a module-level forward hook on the SPPF module stashes that feature
  (WITH grad) onto the module as `_dann_feat`. We then run a second forward on
  an unlabeled target batch to capture the target feature, and add L_dann.
- The hook is a MODULE-LEVEL function (not a closure) and DANNDetectionModel is
  a MODULE-LEVEL subclass, so ModelEMA's deepcopy and ckpt save (deepcopy+half+
  pickle) do not hit the "Can't pickle local object" crash that bit the EDL
  integration earlier.
- domain_head is attached as a model submodule so trainer.build_optimizer picks
  up its params automatically.
- Eval: load best.pt with `import dann_trainer` on sys.path so unpickle resolves
  DANNDetectionModel + the hook + DomainHead. The detection forward ignores the
  domain head entirely.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import SPPF

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dann_modules import DomainHead, dann_bce_loss  # noqa: E402


def _dann_capture_hook(module, inp, out):
    """Module-level forward hook: stash the layer output (with grad) on the module."""
    module._dann_feat = out


def _de_parallel(model):
    return model.module if isinstance(
        model, (nn.parallel.DataParallel, nn.parallel.DistributedDataParallel)
    ) else model


class DANNDetectionModel(DetectionModel):
    """Standard YOLOv8 DetectionModel + a domain-adversarial branch on SPPF feat.

    Extra (picklable) attributes set by the trainer's get_model():
      domain_head   : DomainHead submodule (GRL inside its forward)
      _dann_feat_idx: index into self.model of the hooked SPPF layer
      _dann_lam     : multiplier on the DANN term
    Transient per-batch attributes set by callbacks (cleared after backward):
      _dann_on, _dann_tgt, _dann_beta
    Diagnostics:
      _last_dann, _last_dom_acc
    """

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        # ----- source forward (hook captures SPPF feat with grad) -----
        if preds is None:
            preds = self.forward(batch["img"])
        det_loss, det_items = self.criterion(preds, batch)

        if (self.training and getattr(self, "_dann_on", False)
                and getattr(self, "_dann_tgt", None) is not None):
            feat_mod = self.model[self._dann_feat_idx]
            src_feat = feat_mod._dann_feat
            beta = float(getattr(self, "_dann_beta", 1.0))
            # ----- target forward (unlabeled) -> capture target feat -----
            _ = self.forward(self._dann_tgt)
            tgt_feat = feat_mod._dann_feat

            src_logit = self.domain_head(src_feat, beta)   # (Bs,)
            tgt_logit = self.domain_head(tgt_feat, beta)    # (Bt,)
            dann = dann_bce_loss(src_logit, tgt_logit)

            bs = batch["img"].shape[0]
            det_loss = det_loss + self._dann_lam * dann * bs

            with torch.no_grad():
                pred_src = (src_logit > 0).float()   # source label 0
                pred_tgt = (tgt_logit > 0).float()   # target label 1
                acc = (((pred_src == 0).float().sum() + (pred_tgt == 1).float().sum())
                       / (src_logit.numel() + tgt_logit.numel()))
                self._last_dann = float(dann.detach())
                self._last_dom_acc = float(acc)
        return det_loss, det_items


class DANNDetectionTrainer(DetectionTrainer):
    """DetectionTrainer that swaps in DANNDetectionModel and a SPPF domain head."""

    # configured via class attributes before train()
    dann_lam = 0.3
    dann_imgsz = 640

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        model.__class__ = DANNDetectionModel

        # locate the deepest SPPF layer (P5)
        sppf_idx = max(i for i, m in enumerate(model.model) if isinstance(m, SPPF))
        sppf = model.model[sppf_idx]
        sppf._dann_feat = None
        sppf.register_forward_hook(_dann_capture_hook)

        # infer channel count via a dummy forward (model still on CPU here)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, type(self).dann_imgsz, type(self).dann_imgsz))
        ch = sppf._dann_feat.shape[1]
        sppf._dann_feat = None
        model.train(was_training)

        model.domain_head = DomainHead(in_ch=ch)
        model._dann_feat_idx = sppf_idx
        model._dann_lam = float(type(self).dann_lam)
        model._last_dann = 0.0
        model._last_dom_acc = 0.0
        print(f"[DANNTrainer] SPPF@idx{sppf_idx} ch={ch} -> DomainHead, "
              f"lam={model._dann_lam} (real GRL into backbone)")
        return model
