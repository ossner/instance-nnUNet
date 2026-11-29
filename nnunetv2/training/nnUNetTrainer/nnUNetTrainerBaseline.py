from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerBaseline(nnUNetTrainer):
    """
    Baseline for comparison against the Blob and Voronoi trainers: vanilla nnUNetTrainer (standard global DiceCE,
    loss construction, deep supervision weights and online metrics all inherited unchanged).

    The only difference is that it consumes the same preprocessed data (targets with [binary, instance, Voronoi]
    channels) and strips the targets down to the binary channel before handing over to the vanilla code.
    """

    @staticmethod
    def _strip_to_binary(batch: dict) -> dict:
        if isinstance(batch['target'], list):
            batch['target'] = [t[:, 0:1] for t in batch['target']]
        else:
            batch['target'] = batch['target'][:, 0:1]
        return batch

    def train_step(self, batch: dict) -> dict:
        return super().train_step(self._strip_to_binary(batch))

    def validation_step(self, batch: dict) -> dict:
        return super().validation_step(self._strip_to_binary(batch))
