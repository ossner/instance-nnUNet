from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


class LocalInstanceDiceCELoss(nn.Module):
    """
    Per-instance (local) Dice + CE loss for binary multi-instance segmentation, vectorized via scatter_add_.

    For every ground-truth instance i present in a patch, a DiceCE term is computed over a *domain* D_i:

      mode='voronoi': D_i = Voronoi cell of instance i (all voxels closer to instance i than to any other).
                      False positives are only penalized in the neighbourhood of the instance.
                      id_map = Voronoi map (0 = padding, excluded).
      mode='blob':    D_i = instance i  ∪  background, i.e. all other instances are masked out
                      (blob loss, Kofler et al.). False positives anywhere in the background are penalized.
                      id_map = instance map (0 = background, incl. padding).

    The loss for instance i mirrors nnU-Net's DC_and_CE_loss (weight 1 each, Dice returned as -dc):
        CE_i   = mean cross-entropy over the (non-ignored) voxels of D_i
        Dice_i = (2 * sum_{G_i} p + smooth) / (|G_i| + sum_{D_i} p + smooth)     (foreground class only)
        L_i    = CE_i - Dice_i

    Only instances that have at least one foreground voxel in the (possibly downsampled) patch contribute.
    Aggregation follows Kofler et al.: mean over instances within each image, then mean over the images of the
    batch that contain at least one instance. Both modes share everything except the definition of D_i, so a
    comparison between them isolates the effect of the domain.
    """

    def __init__(self, mode: str, smooth: float = 1e-5, ignore_label: Optional[int] = None):
        super().__init__()
        assert mode in ('voronoi', 'blob'), f'unknown mode {mode}'
        self.mode = mode
        self.smooth = smooth
        self.ignore_label = ignore_label

    def forward(self, net_output: torch.Tensor, binary_target: torch.Tensor, id_map: torch.Tensor) -> torch.Tensor:
        """
        net_output: (b, 2, ...) logits
        binary_target: (b, 1, ...) with values {0, 1} (+ ignore_label)
        id_map: (b, 1, ...) Voronoi map (mode='voronoi') or instance map (mode='blob')
        """
        assert net_output.shape[1] == 2, 'LocalInstanceDiceCELoss expects a binary (2-channel softmax) output'
        b = net_output.shape[0]
        logits = net_output.float()  # accumulate in fp32 regardless of autocast

        tgt = binary_target[:, 0].long()
        if self.ignore_label is not None:
            valid = tgt != self.ignore_label
            tgt = torch.where(valid, tgt, 0)
        else:
            valid = torch.ones_like(tgt, dtype=torch.bool)

        validf = valid.float().reshape(b, -1)
        p_fg = torch.softmax(logits, 1)[:, 1].reshape(b, -1) * validf
        t = (tgt == 1).float().reshape(b, -1) * validf
        ce = F.cross_entropy(logits, tgt, reduction='none').reshape(b, -1) * validf
        ids = id_map[:, 0].long().reshape(b, -1)

        n_ids = int(ids.max().item()) + 1
        if n_ids <= 1:
            return net_output.sum() * 0

        def group_sum(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((b, n_ids), device=x.device, dtype=x.dtype)
            return out.scatter_add_(1, ids, x)

        count = group_sum(validf)
        inter = group_sum(p_fg * t)
        sum_p = group_sum(p_fg)
        sum_t = group_sum(t)
        ce_sum = group_sum(ce)

        if self.mode == 'voronoi':
            # column 0 is padding (no Voronoi cell) -> dropped; the global loss covers it
            inter, sum_p, sum_t, ce_sum, count = (x[:, 1:] for x in (inter, sum_p, sum_t, ce_sum, count))
        else:
            # column 0 is the shared background. Domain of instance i = instance i + background; all other
            # instances are masked out. Instances contain no background, so inter/sum_t need no correction.
            inter, sum_t = inter[:, 1:], sum_t[:, 1:]
            sum_p = sum_p[:, 1:] + sum_p[:, :1]
            ce_sum = ce_sum[:, 1:] + ce_sum[:, :1]
            count = count[:, 1:] + count[:, :1]

        present = sum_t > 0
        dice = (2 * inter + self.smooth) / torch.clip(sum_t + sum_p + self.smooth, 1e-8)
        ce_dom = ce_sum / torch.clip(count, 1)
        per_instance = ce_dom - dice

        n_per_image = present.sum(1)
        has_instances = n_per_image > 0
        if not torch.any(has_instances):
            return net_output.sum() * 0
        per_image = (per_instance * present).sum(1) / torch.clip(n_per_image, 1)
        return per_image[has_instances].mean()


class GlobalAndLocalDiceCELoss(nn.Module):
    """
    L = L_global(DiceCE, standard nnU-Net) + weight_local * L_local(per-instance DiceCE)

    The global term keeps weight 1 so its gradient magnitude is identical to the baseline; the local term is added.

    target layout (produced by DefaultPreprocessor.modify_seg_fn):
        target[:, 0] binary segmentation, target[:, 1] instance map, target[:, 2] Voronoi map
    """

    def __init__(self, global_loss: nn.Module, local_loss: nn.Module, id_channel: int, weight_local: float = 1.0):
        super().__init__()
        self.global_loss = global_loss
        self.local_loss = local_loss
        self.id_channel = id_channel
        self.weight_local = weight_local

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        binary_target = target[:, 0:1]
        l_global = self.global_loss(net_output, binary_target)
        if self.weight_local == 0:
            return l_global
        l_local = self.local_loss(net_output, binary_target, target[:, self.id_channel:self.id_channel + 1])
        return l_global + self.weight_local * l_local
