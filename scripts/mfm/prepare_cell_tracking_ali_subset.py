#!/usr/bin/env python3
"""Prepare a separate MFM snapshot using a recorded ALI cell-tracking subset."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from flow2pc.data.mfm_catalog import digest
from flow2pc.data.mfm_snapshots import read_manifest
from flow2pc.utils.mfm_source import fingerprint


def prepare(original, ali_manifest, mask, destination):
    original, ali_manifest, mask, destination = map(Path, (original, ali_manifest, mask, destination))
    base = read_manifest(original)
    ali = json.loads(ali_manifest.read_text())
    sha = fingerprint(mask)
    source = ali['dataset']['source']
    if (base['profile'] != 'cell_tracking' or base['split_seed'] != 42
            or base['heldout_indices'] or len(base['marginal_sizes']) != 115
            or ali['seed'] != 42 or ali['dataset']['heldout_index'] is not None
            or source['coordinate_order'] != ['x', 'y']
            or source['files']['cell_tracking/prepared/mask_cell4_stack.npy'] != sha
            or base['source_files'][0]['sha256'] != sha):
        raise ValueError('ALI and snapshot source, seed or time grid differ')
    subsets = ali['teacher_subset_indices']
    if set(subsets) != {str(i) for i in range(115)}:
        raise ValueError('Expected subset indices for all 115 frames')
    masks = np.load(mask, mmap_mode='r', allow_pickle=False)
    if masks.ndim != 3 or len(masks) != 115:
        raise ValueError('Expected 115 masks')
    clouds, splits = [], []
    for i, frame in enumerate(masks):
        cloud = np.argwhere(frame)[:, [1, 0]].astype(np.float32)
        raw = subsets[str(i)]
        if (len(raw) != 10 or any(type(x) is not int for x in raw)
                or len(set(raw)) != 10 or min(raw) < 0 or max(raw) >= len(cloud)
                or len(cloud) != base['marginal_sizes'][i]):
            raise ValueError(f'Invalid subset or mask size at frame {i}')
        train = np.asarray(raw, dtype=np.int64)
        old_val = np.load(original / f'{i}_validation.npy', allow_pickle=False)
        val = old_val[~np.isin(old_val, train)]
        if not len(val):
            raise ValueError(f'Empty validation at frame {i}')
        clouds.append(cloud)
        splits.append((train, val))
    points = np.concatenate([x[t] for x, (t, _) in zip(clouds, splits, strict=True)]).astype(np.float64)
    mean, scale = points.mean(0), points.std(0).clip(1e-12)
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.preparing-', dir=destination.parent))
    try:
        arrays = {}
        for i, (cloud, (train, val)) in enumerate(zip(clouds, splits, strict=True)):
            for name, array in {'values': ((cloud - mean) / scale).astype(np.float32),
                                'train': train, 'validation': val}.items():
                file = temporary / f'{i}_{name}.npy'
                np.save(file, array, allow_pickle=False)
                arrays[file.name] = fingerprint(file)
        result = dict(base)
        result.update(split_protocol='cell_tracking_ali_subset_v1', arrays=arrays,
                      normalization={'mean': mean.tolist(), 'scale': scale.tolist(),
                                     'fit_scope': 'observed_training_rows_only',
                                     'fit_time_indices': list(range(115))},
                      subset_provenance={'ali_manifest_sha256': fingerprint(ali_manifest),
                                         'parent_snapshot_identity': base['identity'],
                                         'mfm_replacement_launcher_sha256': fingerprint(Path(__file__).with_name('train_cell_tracking.py')),
                                         'selection': 'recorded_ali_teacher_subset_indices',
                                         'validation': 'parent_validation_excluding_train'},
                      source_files=[{'path': str(mask.resolve()), 'sha256': sha}])
        result.pop('identity', None)
        result['identity'] = digest(result)
        (temporary / 'manifest.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=Path('data/cell_tracking/seed42'))
    parser.add_argument('--ali-manifest', type=Path, required=True)
    parser.add_argument('--mask', type=Path, default=Path('data/cell_tracking/prepared/mask_cell4_stack.npy'))
    parser.add_argument('--output', type=Path, default=Path('data/cell_tracking_ali10/cell_tracking/seed42'))
    args = parser.parse_args()
    print(prepare(args.original, args.ali_manifest, args.mask, args.output))


if __name__ == '__main__':
    main()
