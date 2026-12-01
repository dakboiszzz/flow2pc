"""MFM cell-tracking diagnostics on the six full-mask populations."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from flow2pc.data.mfm_snapshots import load
from flow2pc.evaluation.ode import emd
from flow2pc.pretrain.models.mfm.snapshots import load_teacher
from flow2pc.utils.checkpoint import atomic_json

FRAMES = (0, 24, 49, 74, 99, 114)
FORMAT = "mfm_cell_tracking_full_mask_v1"


@torch.no_grad()
def evaluate_populations(teacher, data, times, *, device, batch_size, steps):
    """Roll out all initial particles and score complete masks in pixel units."""
    if len(times) != 115 or len(data.marginals) != 115 or data.heldout_indices:
        raise ValueError("Cell tracking requires 115 observed frames and no temporal holdouts")
    if batch_size < 1 or steps < 1:
        raise ValueError("batch_size and steps must be positive")
    source = data.marginals[0].flatten(1)
    if not len(source) or source.shape[1] != 2:
        raise ValueError("Cell tracking needs a nonempty 2D initial mask")
    predictions = [[] for _ in FRAMES]
    for chunk in source.split(batch_size):
        state = chunk.to(device)
        predictions[0].append(state.cpu())
        for position, (start, end) in enumerate(zip(FRAMES[:-1], FRAMES[1:], strict=True), 1):
            left, right = float(times[start]), float(times[end])
            dt = (right - left) / steps
            for step in range(steps):
                state = state + dt * teacher.velocity(state, left + step * dt)
                if not torch.isfinite(state).all():
                    raise FloatingPointError(f"Nonfinite cell tracking rollout at frame {end}")
            predictions[position].append(state.cpu())
    mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    paths = [torch.cat(chunks).double() * scale + mean for chunks in predictions]
    references = [data.marginals[index].flatten(1).double() * scale + mean for index in FRAMES]
    if any(not len(reference) or reference.shape[1] != 2 for reference in references):
        raise ValueError("Cell tracking references must be nonempty 2D masks")
    rows = [{"index": index, "frame_number": index + 1, "model_time": float(times[index]),
             "source_count": len(source), "prediction_count": len(prediction),
             "reference_count": len(reference), "w1": emd(reference, prediction)}
            for index, reference, prediction in zip(FRAMES, references, paths, strict=True)]
    return rows, paths, references


def render(data, run_dir, paths, references):
    import matplotlib.pyplot as plt
    from PIL import Image

    masks = [Path(item["path"]) for item in data.source_info["source_files"]
             if Path(item["path"]).name == "mask_cell4_stack.npy"]
    if len(masks) != 1:
        raise ValueError("Cell tracking manifest must identify the source mask stack")
    image_dir = masks[0].parent.parent / "PhC-C2DH-U373" / "01"
    image_paths = [image_dir / f"t{index:03d}.tif" for index in FRAMES]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Cell tracking microscopy images missing: {missing}")
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), squeeze=False)
    try:
        for axis, index, path, reference, image_path in zip(
                axes.flat, FRAMES, paths, references, image_paths, strict=True):
            with Image.open(image_path) as handle:
                background = np.asarray(handle).copy()
            axis.imshow(background, cmap="gray", origin="upper")
            axis.scatter(reference[:, 0], reference[:, 1], s=1, alpha=.12, color="cyan")
            axis.scatter(path[:, 0], path[:, 1], s=2, alpha=.35, color="red")
            axis.set(xlim=(0, background.shape[1]), ylim=(background.shape[0], 0),
                     title=f"teacher | frame {index + 1}")
            axis.axis("off")
        figure.suptitle("Full masks | cyan: observed, red: teacher rollout")
        figure.savefig(run_dir / "teacher_overlay_six_frames.png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    try:
        observed = torch.stack([values.mean(0) for values in references]).numpy()
        predicted = torch.stack([values.mean(0) for values in paths]).numpy()
        for dimension, axis in enumerate(axes):
            axis.plot(FRAMES, observed[:, dimension], marker="o", label="observed")
            axis.plot(FRAMES, predicted[:, dimension], marker="o", label="teacher")
            axis.set(xlabel="frame index", ylabel=f"{'x' if dimension == 0 else 'y'} centroid (pixels)")
            axis.legend()
        figure.tight_layout()
        figure.savefig(run_dir / "teacher_centroids_six_frames.png", dpi=150)
    finally:
        plt.close(figure)
    return ["teacher_overlay_six_frames.png", "teacher_centroids_six_frames.png"]


def evaluate_run(run_dir, *, device="cpu", batch_size=512, steps=100, force=False, render_plots=True):
    run_dir = Path(run_dir).expanduser().resolve()
    if json.loads((run_dir / "status.json").read_text()).get("status") != "complete":
        raise ValueError(f"MFM run is not complete: {run_dir}")
    pair = json.loads((run_dir / "teacher_pair.json").read_text())
    binding = pair["binding"]
    if binding["profile"] != "cell_tracking":
        raise ValueError("Expected a cell tracking snapshot teacher")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    teacher = load_teacher({"checkpoint_path": str(run_dir / "checkpoints/flow.pt"),
                            "geopath_checkpoint": str(run_dir / "checkpoints/geopath.pt"),
                            "repo_path": config["model"]["params"]["source_root"]}, device)
    data = load({"data_dir": binding["prepared_path"]},
                {"teacher_metadata": {"snapshot_identity": binding["snapshot_identity"]}})
    destination = run_dir / "eval" / "cell_tracking_full_mask.json"
    if destination.exists() and not force:
        cached = json.loads(destination.read_text())
        if (cached.get("format") == FORMAT and cached.get("snapshot_identity") == binding["snapshot_identity"]
                and cached.get("flow_sha256") == pair["files"]["flow"]["sha256"]
                and cached.get("steps_per_interval") == steps
                and cached.get("rollout_batch_size") == batch_size
                and cached.get("frame_indices") == list(FRAMES)
                and (not render_plots or (cached.get("images") and all(
                    (run_dir / name).is_file() for name in cached["images"])))):
            return cached
        raise ValueError(f"Existing evaluation has different settings or provenance: {destination}; use force to replace it")
    rows, paths, references = evaluate_populations(teacher, data, binding["model_times"],
                                                    device=device, batch_size=batch_size, steps=steps)
    images = render(data, run_dir, paths, references) if render_plots else []
    report = {"format": FORMAT, "profile": "cell_tracking", "snapshot_identity": binding["snapshot_identity"],
              "flow_sha256": pair["files"]["flow"]["sha256"], "metric": "uniform_mass_euclidean_w1",
              "coordinate_space": "original pixel coordinates", "solver": "euler",
              "steps_per_interval": steps, "rollout_batch_size": batch_size,
              "source_index": 0, "source_count": len(paths[0]), "frame_indices": list(FRAMES),
              "scored_indices": list(FRAMES[1:]), "per_frame": rows,
              "mean_w1": float(np.mean([row["w1"] for row in rows[1:]])),
              "scope": "full-mask diagnostic at observed times; not a temporal test",
              "images": images, "holdouts": {}, "test_EMD": None, "test_EMD_raw": None,
              "mean_distance_from_sphere": None}
    atomic_json(destination, report)
    atomic_json(run_dir / "eval/status.json", {"status": "complete", "report": str(destination)})
    return report
