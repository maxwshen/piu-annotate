"""Command-line entry point for the canonical limb-use dataset builder."""

import argparse
import json
from pathlib import Path

from piu_annotate.transformer.dataset import DatasetBuildConfig, build_canonical_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source_root",
        type=Path,
        default=Path("artifacts/manual-chartstructs"),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("artifacts/limbuse-dataset-v1"),
    )
    parser.add_argument("--seed", type=int, default=260831)
    parser.add_argument("--rebuild", action="store_true")
    namespace = parser.parse_args(argv)
    result = build_canonical_dataset(
        DatasetBuildConfig(
            namespace.source_root,
            namespace.output_root,
            seed=namespace.seed,
            rebuild=namespace.rebuild,
        )
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
