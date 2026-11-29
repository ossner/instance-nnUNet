from nnunetv2.training.nnUNetTrainer.nnUNetTrainerInstanceBase import nnUNetTrainerInstanceBase


class nnUNetTrainerBalancedVoronoi(nnUNetTrainerInstanceBase):
    """
    Global DiceCE + size-balanced per-instance DiceCE within Voronoi cells.

    Ablation of nnUNetTrainerVoronoi: identical except that instances are weighted by w_i = V_i ** -0.5 (V_i =
    instance volume in the full preprocessed case, not the patch) instead of equally, so small instances get more
    weight than large ones within each image (instance_weight_power = 0 recovers nnUNetTrainerVoronoi).

    The former intra-region class-balanced CE is not used: weighting foreground and background 50/50 per cell
    decalibrates the softmax and biases argmax towards over-segmentation. It is still available as
    local_loss_kwargs['ce_mode'] = 'class_balanced' for a separate ablation.
    See nnunetv2.training.loss.instance_losses.LocalInstanceDiceCELoss.
    """
    local_mode = 'voronoi'
    local_loss_weight = 1.0
    local_loss_kwargs = {'instance_weight_power': -0.5}
