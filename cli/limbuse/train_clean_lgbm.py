"""Train unchanged LightGBM limb models from canonical clean splits."""

import argparse
import json
from pathlib import Path

from piu_annotate.transformer.baseline import train_clean_suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=Path("artifacts/limbuse-dataset-v1"),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("artifacts/models/limbuse-clean-v1"),
    )
    parser.add_argument(
        "--singles_or_doubles",
        choices=("singles", "doubles"),
        default="singles",
    )
    parser.add_argument("--rebuild", action="store_true")
    namespace = parser.parse_args(argv)
    result = train_clean_suite(
        namespace.dataset_root,
        namespace.output_root,
        namespace.singles_or_doubles,
        rebuild=namespace.rebuild,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
