from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


class LocalInstanceDiceCELoss(nn.Module):
    """
    Per-instance (local) overlap + CE loss for binary multi-instance segmentation, vectorized via scatter_add_.

    For every ground-truth instance i present in a patch, a loss term is computed over a *domain* D_i:

      mode='voronoi': D_i = Voronoi cell of instance i (all voxels closer to instance i than to any other).
                      False positives are only penalized in the neighbourhood of the instance.
                      id_map = Voronoi map (0 = padding, excluded).
      mode='blob':    D_i = instance i  ∪  background, i.e. all other instances are masked out
                      (blob loss, Kofler et al.). False positives anywhere in the background are penalized.
                      id_map = instance map (0 = background, incl. padding).

    Per instance (mirrors nnU-Net's DC_and_CE_loss: weight 1 each, overlap term returned negated):
        L_i = CE_i - Overlap_i
      ce_mode='mean':            CE_i = mean CE over the (non-ignored) voxels of D_i
      ce_mode='class_balanced':  CE_i = 0.5 * mean CE over G_i + 0.5 * mean CE over D_i \\ G_i
                                 (NOTE: reweights foreground per voxel by |D_i \\ G_i| / |G_i|; this shifts the
                                 optimum away from calibrated probabilities and biases argmax towards
                                 over-segmentation. Off by default.)
      overlap='dice':            Overlap_i = (2 TP + s) / (2 TP + FP + FN + s)          (soft, foreground class)
      overlap='adaptive_tversky' Overlap_i = (TP + s) / (TP + a_i FP + b_i FN + s)
                                 a_i = A + B * r_i, b_i = A + B * (1 - r_i), r_i = FP / (FP + FN) (0.5 if 0),
                                 computed per instance and DETACHED (Chen et al., adaptive region-specific loss,
                                 with Voronoi cells/instances as regions). a_i + b_i = 2A + B (=1 for the defaults),
                                 a_i = b_i = 0.5 gives Dice. Missed / under-segmented instances (FN-dominated) get
                                 b_i -> A + B, over-segmented ones a_i -> A + B.
      TP, FP, FN are soft counts within D_i.

    Only instances with at least one foreground voxel in the (possibly downsampled) patch contribute.
    Aggregation (Kofler et al.): weighted mean over instances within each image, then mean over the images of the
    batch that contain at least one instance. Instance weights w_i = V_i ** instance_weight_power, where V_i is the
    instance volume in the full preprocessed case (not the patch; read from size_map, which stores round(sqrt(V_i))
    on the instance voxels). instance_weight_power=0 -> every instance counts equally (no size_map needed);
    < 0 -> small instances are up-weighted.
    """

    def __init__(self, mode: str, smooth: float = 1e-5, ignore_label: Optional[int] = None,
                 overlap: str = 'dice', ce_mode: str = 'mean', tversky_A: float = 0.3, tversky_B: float = 0.4,
                 instance_weight_power: float = 0.0):
        super().__init__()
        assert mode in ('voronoi', 'blob'), f'unknown mode {mode}'
        assert overlap in ('dice', 'adaptive_tversky'), f'unknown overlap {overlap}'
        assert ce_mode in ('mean', 'class_balanced'), f'unknown ce_mode {ce_mode}'
        self.mode = mode
        self.smooth = smooth
        self.ignore_label = ignore_label
        self.overlap = overlap
        self.ce_mode = ce_mode
        self.tversky_A = tversky_A
        self.tversky_B = tversky_B
        self.instance_weight_power = instance_weight_power

    @property
    def needs_size_map(self) -> bool:
        return self.instance_weight_power != 0

    def forward(self, net_output: torch.Tensor, binary_target: torch.Tensor, id_map: torch.Tensor,
                size_map: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        net_output: (b, 2, ...) logits
        binary_target: (b, 1, ...) with values {0, 1} (+ ignore_label)
        id_map: (b, 1, ...) Voronoi map (mode='voronoi') or instance map (mode='blob')
        size_map: (b, 1, ...) round(sqrt(instance volume)) on instance voxels, 0 elsewhere. Only needed if
                  instance_weight_power != 0.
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

        if self.mode == 'blob':
            # guard: the blob domains assume the background (id 0) holds no foreground. Label channels are
            # interpolated independently during augmentation, so exclude any inconsistent voxel from the local loss.
            valid = valid & ~((tgt == 1) & (id_map[:, 0] == 0))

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

        stats = {
            'count': group_sum(validf),
            'tp': group_sum(p_fg * t),
            'sum_p': group_sum(p_fg),
            'sum_t': group_sum(t),
            'ce': group_sum(ce),
        }
        if self.ce_mode == 'class_balanced':
            stats['ce_fg'] = group_sum(ce * t)

        # restrict to domains D_i
        if self.mode == 'voronoi':
            # column 0 is padding (no Voronoi cell) -> dropped; the global loss covers it
            stats = {k: v[:, 1:] for k, v in stats.items()}
        else:
            # column 0 is the shared background; domain of instance i = instance i + background (other instances
            # masked out). Background contains no foreground, so adding column 0 is correct for every statistic.
            stats = {k: v[:, 1:] + v[:, :1] for k, v in stats.items()}

        tp, sum_p, sum_t = stats['tp'], stats['sum_p'], stats['sum_t']
        present = sum_t > 0

        # CE term
        if self.ce_mode == 'mean':
            ce_i = stats['ce'] / torch.clip(stats['count'], 1)
        else:
            n_fg, n_bg = sum_t, stats['count'] - sum_t
            has_fg, has_bg = (n_fg > 0).float(), (n_bg > 0).float()
            ce_fg = stats['ce_fg'] / torch.clip(n_fg, 1)
            ce_bg = (stats['ce'] - stats['ce_fg']) / torch.clip(n_bg, 1)
            ce_i = (ce_fg * has_fg + ce_bg * has_bg) / torch.clip(has_fg + has_bg, 1)

        # overlap term
        if self.overlap == 'dice':
            overlap_i = (2 * tp + self.smooth) / torch.clip(sum_t + sum_p + self.smooth, 1e-8)
        else:
            fp = torch.clip(sum_p - tp, min=0)
            fn = torch.clip(sum_t - tp, min=0)
            with torch.no_grad():
                err = fp + fn
                r = torch.where(err > 0, fp / torch.clip(err, 1e-8), torch.full_like(err, 0.5))
                alpha = self.tversky_A + self.tversky_B * r
                beta = self.tversky_A + self.tversky_B * (1 - r)
            overlap_i = (tp + self.smooth) / torch.clip(tp + alpha * fp + beta * fn + self.smooth, 1e-8)

        per_instance = ce_i - overlap_i

        # instance weights
        if self.needs_size_map:
            assert size_map is not None, 'instance_weight_power != 0 requires the instance size channel'
            sz = size_map[:, 0].float().reshape(b, -1) * t  # only foreground voxels carry the size
            sqrt_vol = torch.zeros((b, n_ids), device=sz.device, dtype=sz.dtype)
            sqrt_vol = sqrt_vol.scatter_reduce_(1, ids, sz, reduce='amax', include_self=True)
            sqrt_vol = sqrt_vol[:, 1:]  # instance i's voxels have id i in both modes
            w = torch.clip(sqrt_vol, min=1) ** (2 * self.instance_weight_power)
        else:
            w = torch.ones_like(per_instance)
        w = w * present

        w_per_image = w.sum(1)
        has_instances = w_per_image > 0
        if not torch.any(has_instances):
            return net_output.sum() * 0
        per_image = (per_instance * w).sum(1) / torch.clip(w_per_image, 1e-8)
        return per_image[has_instances].mean()


class GlobalAndLocalDiceCELoss(nn.Module):
    """
    L = L_global(DiceCE, standard nnU-Net) + weight_local * L_local(per-instance loss)

    The global term keeps weight 1 so its gradient magnitude is identical to the baseline; the local term is added.

    target layout (produced by DefaultPreprocessor.modify_seg_fn):
        target[:, 0] binary segmentation, target[:, 1] instance map, target[:, 2] Voronoi map,
        target[:, 3] round(sqrt(instance volume)) on instance voxels
    """

    def __init__(self, global_loss: nn.Module, local_loss: LocalInstanceDiceCELoss, id_channel: int,
                 weight_local: float = 1.0, size_channel: int = 3):
        super().__init__()
        self.global_loss = global_loss
        self.local_loss = local_loss
        self.id_channel = id_channel
        self.size_channel = size_channel
        self.weight_local = weight_local

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        binary_target = target[:, 0:1]
        l_global = self.global_loss(net_output, binary_target)
        if self.weight_local == 0:
            return l_global
        size_map = None
        if self.local_loss.needs_size_map:
            assert target.shape[1] > self.size_channel, \
                'target has no instance size channel - re-run preprocessing with the current modify_seg_fn'
            size_map = target[:, self.size_channel:self.size_channel + 1]
        l_local = self.local_loss(net_output, binary_target, target[:, self.id_channel:self.id_channel + 1],
                                  size_map)
        return l_global + self.weight_local * l_local
