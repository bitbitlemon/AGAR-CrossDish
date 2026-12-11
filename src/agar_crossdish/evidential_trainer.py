"""EvidentialDetectionTrainer — make ultralytics actually train with the
EvidentialDetect head + v8EvidentialDetectionLoss (soft-target EDL).

Root cause this fixes (two layers):
  1. DetectionTrainer.get_model() rebuilds a fresh DetectionModel from cfg/weights,
     discarding any head swap done on yolo.model beforehand. So the EvidentialDetect
     head + EDL loss never participated. We override get_model() to apply the swap
     to the model the trainer actually trains.
  2. The previous fix attached a LOCAL CLOSURE to model.init_criterion. ModelEMA
     deepcopies the model at init (after get_model), so save_model() deepcopy(ema)
     tried to pickle that closure and crashed with a "Can't pickle local object"
     error. We now re-class the model to the module-level EvidentialDetectionModel
     whose init_criterion is a real method + picklable attrs. EMA deepcopy + ckpt
     save both work.

Usage:
    from evidential_trainer import EvidentialDetectionTrainer
    EvidentialDetectionTrainer.edl_mode = "soft_kl"   # or "mse_only"
    EvidentialDetectionTrainer.edl_T_warm = 10
    yolo.train(trainer=EvidentialDetectionTrainer, ...)
"""
import torch.nn as nn
from ultralytics.models.yolo.detect import DetectionTrainer

from evidential_detect import make_evidential_model, inject_ibn


def _de_parallel(model):
    """Unwrap DDP/DataParallel to the underlying module."""
    return model.module if isinstance(model, (nn.parallel.DataParallel,
                                              nn.parallel.DistributedDataParallel)) else model


class EvidentialDetectionTrainer(DetectionTrainer):
    """DetectionTrainer that trains the EvidentialDetect head with EDL loss."""

    # configured via class attributes before train() (ultralytics instantiates
    # the trainer itself, so we cannot pass extra constructor args)
    edl_mode = "soft_kl"
    edl_T_warm = 10
    use_ibn = False
    ibn_layers = (1, 2, 3, 4)
    ibn_ratio = 0.5

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        mode = type(self).edl_mode
        t_warm = type(self).edl_T_warm
        make_evidential_model(model, edl_mode=mode, edl_T_warm=t_warm)
        if type(self).use_ibn:
            inject_ibn(model, layer_indices=tuple(type(self).ibn_layers), ratio=type(self).ibn_ratio)
        print(f"[EvidentialTrainer] head->EvidentialDetect, model->EvidentialDetectionModel, "
              f"loss->EDL(mode={mode}, T_warm={t_warm})")
        return model

    def _update_edl_epoch(self):
        m = _de_parallel(self.model)
        crit = getattr(m, "criterion", None)
        if crit is not None and hasattr(crit, "set_epoch"):
            crit.set_epoch(self.epoch)
            if self.epoch % 5 == 0:
                print(f"[EvidentialTrainer] ep={self.epoch} lambda_t={crit._lambda_t():.3f}")
