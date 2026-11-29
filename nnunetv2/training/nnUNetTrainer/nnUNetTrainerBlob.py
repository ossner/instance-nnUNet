from nnunetv2.training.nnUNetTrainer.nnUNetTrainerInstanceBase import nnUNetTrainerInstanceBase


class nnUNetTrainerBlob(nnUNetTrainerInstanceBase):
    """
    Global DiceCE + blob loss (Kofler et al.) with DiceCE as the per-instance criterion: for every instance, all
    other instances are masked out and DiceCE is computed over instance + background.
    See nnunetv2.training.loss.instance_losses.LocalInstanceDiceCELoss (mode='blob').
    """
    local_mode = 'blob'
    local_loss_weight = 1.0
