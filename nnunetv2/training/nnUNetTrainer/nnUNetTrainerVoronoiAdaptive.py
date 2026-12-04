from nnunetv2.training.nnUNetTrainer.nnUNetTrainerInstanceBase import nnUNetTrainerInstanceBase


class nnUNetTrainerVoronoiAdaptive(nnUNetTrainerInstanceBase):
    """
    Global DiceCE + per-instance CE + adaptive Tversky (Chen et al., adaptive region-specific loss) computed within
    each instance's Voronoi cell.

    Ablation of nnUNetTrainerVoronoi: identical except that the local Dice is replaced by the adaptive Tversky index.
    Every instance is one region with equal weight, so the adaptive FP/FN trade-off is decided per instance: a missed
    or under-segmented (small) instance is FN-dominated and gets beta -> A + B = 0.7, i.e. its false negatives are
    penalized more strongly than a global Dice/Tversky would, independently of the other (large) instances.
    alpha/beta are detached (treated as weights, not optimized through).
    See nnunetv2.training.loss.instance_losses.LocalInstanceDiceCELoss.
    """
    local_mode = 'voronoi'
    local_loss_weight = 1.0
    local_loss_kwargs = {'overlap': 'adaptive_tversky', 'tversky_A': 0.3, 'tversky_B': 0.4}
