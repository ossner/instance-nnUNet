import numpy as np
import torch
from torch import autocast

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.instance_losses import GlobalAndLocalDiceCELoss, LocalInstanceDiceCELoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerInstanceBase(nnUNetTrainer):
    """
    Shared base for trainers that add a local (per-instance) DiceCE term to the standard global DiceCE.

    Everything except the additional local loss term is identical to vanilla nnUNetTrainer:
      - global loss: DC_and_CE_loss with MemoryEfficientSoftDiceLoss, ignore label handling, torch.compile of dc
      - deep supervision weights (lowest resolution output weight 0, or 1e-6 for DDP without compile)
      - online validation metrics (hard argmax pseudo Dice via nnUNetTrainer._compute_online_eval_metrics)

    Expects targets with channels [binary, instance map, Voronoi map, sqrt(instance volume)] (see DefaultPreprocessor.modify_seg_fn).
    """
    local_mode: str = None  # 'voronoi' or 'blob'
    local_loss_weight: float = 1.0
    # further LocalInstanceDiceCELoss options (overlap, ce_mode, tversky_A/B, instance_weight_power)
    local_loss_kwargs: dict = {}

    INSTANCE_CHANNEL = 1
    VORONOI_CHANNEL = 2
    SIZE_CHANNEL = 3

    def _build_loss(self):
        assert not self.label_manager.has_regions and self.label_manager.num_segmentation_heads == 2, \
            'Instance-aware local losses are implemented for binary (background/foreground) segmentation only'
        assert self.local_mode in ('voronoi', 'blob')

        # identical to nnUNetTrainer._build_loss (non-region branch)
        global_loss = DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice,
                                      'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1,
                                     weight_dice=1, ignore_label=self.label_manager.ignore_label,
                                     dice_class=MemoryEfficientSoftDiceLoss)
        if self._do_i_compile():
            global_loss.dc = torch.compile(global_loss.dc)

        local_loss = LocalInstanceDiceCELoss(self.local_mode, smooth=1e-5,
                                             ignore_label=self.label_manager.ignore_label,
                                             **self.local_loss_kwargs)
        id_channel = self.VORONOI_CHANNEL if self.local_mode == 'voronoi' else self.INSTANCE_CHANNEL
        loss = GlobalAndLocalDiceCELoss(global_loss, local_loss, id_channel, self.local_loss_weight,
                                        size_channel=self.SIZE_CHANNEL)

        # identical to nnUNetTrainer._build_loss
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        return loss

    # train_step: inherited unchanged; the multi-channel target is passed to self.loss as-is.

    def validation_step(self, batch: dict) -> dict:
        # identical to nnUNetTrainer.validation_step, except that the loss sees the full multi-channel target and
        # the online metrics only see the binary segmentation channel
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            del data
            l = self.loss(output, target)

        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        return self._compute_online_eval_metrics(output, target[:, 0:1], l)
