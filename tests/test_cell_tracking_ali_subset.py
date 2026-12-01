import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from flow2pc.data.mfm_catalog import digest
from flow2pc.data.mfm_snapshots import load
from flow2pc.utils.mfm_source import fingerprint
from scripts.mfm.prepare_cell_tracking_ali_subset import prepare


def test_cell_tracking_default_recipes_use_ali10():
    root = Path(__file__).resolve().parents[1]
    expected = "data/cell_tracking_ali10/cell_tracking/seed42"
    for method in ("mfm", "mmfm"):
        config = yaml.safe_load((root / f"configs/pretrain/{method}/{method}_cell_tracking.yaml").read_text())
        assert config["data"]["root"] == expected
        assert config["data"]["params"]["profile"] == "cell_tracking"
        assert config["seed"] == 42


def test_ali_subset_preserves_validation_and_identity(tmp_path):
    masks = np.ones((115, 3, 4), dtype=np.uint8)
    mask = tmp_path / 'mask.npy'
    np.save(mask, masks)
    sha = fingerprint(mask)
    original = tmp_path / 'original'
    original.mkdir()
    arrays = {}
    for i in range(115):
        for key, values in {'values': np.zeros((12, 2), dtype=np.float32),
                            'train': np.arange(10), 'validation': np.arange(10, 12)}.items():
            path = original / f'{i}_{key}.npy'
            np.save(path, values)
            arrays[path.name] = fingerprint(path)
    manifest = {'format': 'mfm_snapshots_v1', 'profile': 'cell_tracking',
                'spec': {'family': 'cell_tracking', 'dim': 2}, 'split_seed': 42,
                'heldout_indices': [], 'marginal_sizes': [12] * 115,
                'model_times': np.linspace(0, 1, 115).tolist(),
                'metric_reference_count': 0, 'arrays': arrays,
                'source_files': [{'path': str(mask), 'sha256': sha}]}
    manifest['identity'] = digest(manifest)
    (original / 'manifest.json').write_text(json.dumps(manifest))
    ali = {'seed': 42, 'dataset': {'heldout_index': None, 'source': {
        'coordinate_order': ['x', 'y'],
        'files': {'cell_tracking/prepared/mask_cell4_stack.npy': sha}}},
        'teacher_subset_indices': {str(i): list(range(1, 11)) for i in range(115)}}
    ali_path = tmp_path / 'ali.json'
    ali_path.write_text(json.dumps(ali))
    output = tmp_path / 'output'
    prepare(original, ali_path, mask, output)
    data = load({'data_dir': str(output)}, {})
    assert len(data.train_marginals[0]) == 10
    assert data.split_indices['0']['train'] == list(range(1, 11))
    assert data.split_indices['0']['validation'] == [11]
    assert np.allclose(np.concatenate([x.numpy() for x in data.train_marginals]).mean(0), 0, atol=1e-6)
    with pytest.raises(FileExistsError):
        prepare(original, ali_path, mask, output)
    ali['teacher_subset_indices']['0'][0] = 100
    ali_path.write_text(json.dumps(ali))
    with pytest.raises(ValueError, match='subset'):
        prepare(original, ali_path, mask, tmp_path / 'bad')


def test_mfm_replacement_loader_uses_128_samples():
    pytest.importorskip('pytorch_lightning')
    import torch
    from types import SimpleNamespace
    from scripts.mfm import train_cell_tracking as launcher

    frames = [torch.arange(10).reshape(-1, 1).float() for _ in range(2)]
    data = SimpleNamespace(observed_indices=[0, 1], train_marginals=frames,
        validation_marginals=[torch.arange(256).reshape(-1, 1).float()] * 2,
        metric_marginals=frames,
        source_info={'split_protocol': 'cell_tracking_ali_subset_v1',
                     'subset_provenance': {'mfm_replacement_launcher_sha256':
                                           fingerprint(launcher.__file__)}})
    module = launcher.data_module(data, 128)
    assert module.batch_size == 128
    loader = module.train_dataloader().iterables['train_samples'].iterables[0]
    sample = next(iter(loader))
    assert sample.shape == (128, 1)
    assert len(torch.unique(sample)) <= 10


def test_main_snapshot_route_uses_replacement_loader_and_restores_it(monkeypatch, tmp_path):
    from flow2pc.pretrain.models.mfm import snapshot_native, snapshots, trainer

    (tmp_path / 'manifest.json').write_text(json.dumps({'split_protocol': 'cell_tracking_ali_subset_v1'}))
    original = snapshot_native.data_module
    observed = {}

    def fake_run(resolved):
        observed['loader'] = snapshot_native.data_module
        return tmp_path

    monkeypatch.setattr(snapshots, 'run', fake_run)
    monkeypatch.setattr(trainer, 'reserve_snapshot_output', lambda resolved: resolved)
    config = {'data': {'root': str(tmp_path)}, 'evaluation': {'enabled': False}}
    assert trainer.run({'backend': 'snapshots', 'config': config}) == tmp_path
    assert observed['loader'] is not original
    assert observed['loader'].__module__ == 'mfm_cell_tracking_launcher'
    assert snapshot_native.data_module is original
