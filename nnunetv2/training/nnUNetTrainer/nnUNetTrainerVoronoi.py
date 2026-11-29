from nnunetv2.training.nnUNetTrainer.nnUNetTrainerInstanceBase import nnUNetTrainerInstanceBase


class nnUNetTrainerVoronoi(nnUNetTrainerInstanceBase):
    """
    Global DiceCE + per-instance DiceCE computed within each instance's Voronoi cell.
    See nnunetv2.training.loss.instance_losses.LocalInstanceDiceCELoss (mode='voronoi').
    """
    local_mode = 'voronoi'
    local_loss_weight = 1.0
