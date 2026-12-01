#!/usr/bin/env python3
"""Launch MFM on the ALI subset with replacement batches, preserving old adapters."""
import runpy
import sys
from pathlib import Path

from flow2pc.pretrain.models.mfm import snapshot_native
from flow2pc.utils.mfm_source import fingerprint


def data_module(data, batch_size):
    if data.source_info.get('split_protocol') != 'cell_tracking_ali_subset_v1':
        raise ValueError('This launcher requires the cell-tracking ALI subset snapshot')
    if data.source_info['subset_provenance'].get('mfm_replacement_launcher_sha256') != fingerprint(__file__):
        raise ValueError('MFM replacement launcher differs from snapshot provenance; prepare a new snapshot')
    from pytorch_lightning import LightningDataModule
    from pytorch_lightning.utilities.combined_loader import CombinedLoader
    from torch.utils.data import DataLoader, RandomSampler

    observed = data.observed_indices
    if (any(len(data.train_marginals[i]) != 10 for i in observed)
            or any(len(data.validation_marginals[i]) < batch_size for i in observed)):
        raise ValueError('ALI10 requires ten train points and a full validation batch per frame')
    metric_batch = min(len(data.metric_marginals[i]) for i in observed)

    class ReplacementDataModule(LightningDataModule):
        def __init__(self):
            super().__init__()
            self.batch_size = batch_size
            self.num_timesteps = len(observed)

        def combined(self, validation):
            frames = data.validation_marginals if validation else data.train_marginals
            loaders = []
            for i in observed:
                sampler = None if validation else RandomSampler(frames[i], replacement=True, num_samples=batch_size)
                loaders.append(DataLoader(frames[i], batch_size=batch_size, sampler=sampler,
                                          drop_last=True, num_workers=0))
            metrics = [DataLoader(data.metric_marginals[i], batch_size=metric_batch,
                                  shuffle=True, num_workers=0) for i in observed]
            return CombinedLoader({('val_samples' if validation else 'train_samples'):
                                   CombinedLoader(loaders, mode='min_size'),
                                   'metric_samples': CombinedLoader(metrics, mode='min_size')},
                                  mode='max_size_cycle')

        def train_dataloader(self):
            return self.combined(False)

        def val_dataloader(self):
            return self.combined(True)

    return ReplacementDataModule()


if __name__ == '__main__':
    snapshot_native.data_module = data_module
    root = Path(__file__).resolve().parents[2]
    sys.argv[0] = str(root / 'main.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
