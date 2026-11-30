"""Explicit data preparation entry point; never trains or evaluates a model."""

import argparse
from pathlib import Path

from flow2pc.data.mfm_catalog import DATA_ROOT, PREPARED_ROOT, PROFILES
from flow2pc.data.mfm_snapshots import prepare_dataset
from flow2pc.utils.paths import MFM_PRETRAIN_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--data-root", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--catalog-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-root", type=Path, default=MFM_PRETRAIN_ROOT)
    parser.add_argument("--multi-heldout-index", type=int, choices=(1, 2), default=1)
    parser.add_argument("--cite-heldout-index", type=int, choices=(1, 2), default=1)
    parser.add_argument("--st-heldout-index", type=int, choices=(1, 2), default=1)
    parser.add_argument("--eb-heldout-index", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--knot-samples-per-time", type=int)
    args = parser.parse_args()
    print(prepare_dataset(
        args.profile, args.data_root, args.seed, args.source_root,
        catalog_root=args.catalog_root, multi_heldout_index=args.multi_heldout_index,
        cite_heldout_index=args.cite_heldout_index,
        st_heldout_index=args.st_heldout_index,
        eb_heldout_index=args.eb_heldout_index,
        knot_samples_per_time=args.knot_samples_per_time,
    ))


if __name__ == "__main__":
    main()
