"""Evaluate one frozen LightGBM/Transformer family and evaluation mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from piu_annotate.transformer.dataset import precomputed_dataset_checksum
from piu_annotate.transformer.evaluation import (
    EVALUATION_MODES,
    MODEL_FAMILIES,
    SCHEMA_VERSION,
    _prediction_schema_sha256,
    _repository_root,
    evaluate_lightgbm_cold_start,
    evaluate_lightgbm_realistic,
    evaluate_lightgbm_teacher_forced,
    evaluate_transformer_cold_start,
    evaluate_transformer_realistic,
    evaluate_transformer_teacher_forced,
    evaluation_revision,
    load_clean_model_suite,
    load_selected_evaluation_charts,
    load_transformer_for_evaluation,
    validate_test_freeze,
    write_evaluation,
)


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _portable_path(path: Path) -> str:
    if not path.is_absolute():
        if ".." in path.parts:
            raise ValueError("paths must not contain parent traversal")
        return path.as_posix()
    try:
        return path.relative_to(_repository_root().resolve(strict=True)).as_posix()
    except ValueError as error:
        raise ValueError(f"path must be repository-contained: {path}") from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_family", required=True, choices=MODEL_FAMILIES)
    parser.add_argument("--evaluation_mode", required=True, choices=EVALUATION_MODES)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument(
        "--singles_or_doubles", required=True, choices=("singles", "doubles")
    )
    parser.add_argument("--dataset_root", required=True, type=Path)
    parser.add_argument(
        "--model_root",
        type=Path,
        help="LightGBM suite directory (required for --model_family lightgbm)",
    )
    parser.add_argument(
        "--model_config",
        type=Path,
        help="LightGBM model-config.yaml (required for --model_family lightgbm)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Transformer checkpoint (required for --model_family transformer)",
    )
    parser.add_argument("--output_root", required=True, type=Path)
    parser.add_argument(
        "--frozen_config",
        type=Path,
        help="Complete frozen-config.json (required for --split test)",
    )
    parser.add_argument("--model_id")
    parser.add_argument("--seed", type=_nonnegative_int, default=260831)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rebuild", action="store_true")
    return parser


def _family_requirements(parser, namespace) -> None:
    if namespace.model_family == "lightgbm":
        if namespace.model_root is None or namespace.model_config is None:
            parser.error(
                "--model_root and --model_config are required for "
                "--model_family lightgbm"
            )
        if namespace.checkpoint is not None:
            parser.error("--checkpoint is only valid for --model_family transformer")
    else:
        if namespace.checkpoint is None:
            parser.error("--checkpoint is required for --model_family transformer")
        if namespace.model_root is not None or namespace.model_config is not None:
            parser.error(
                "--model_root/--model_config are only valid for "
                "--model_family lightgbm"
            )
    if namespace.split == "test" and namespace.frozen_config is None:
        parser.error("--frozen_config is required for --split test")
    if namespace.split != "test" and namespace.frozen_config is not None:
        parser.error("--frozen_config is only valid for --split test")


def main(argv=None):
    parser = build_parser()
    namespace = parser.parse_args(argv)
    _family_requirements(parser, namespace)

    family = namespace.model_family
    evaluation_mode = namespace.evaluation_mode
    mode = namespace.singles_or_doubles
    identity_path = namespace.model_root if family == "lightgbm" else namespace.checkpoint
    try:
        model_id = namespace.model_id or _portable_path(identity_path)
    except ValueError as error:
        parser.error(str(error))
    if not model_id or Path(model_id).is_absolute():
        parser.error("--model_id must be nonempty and not an absolute path")

    # This call must stay before dataset identity, manifest selection, model
    # loading, path inspection, or chart access for the frozen test split.
    if namespace.split == "test":
        validate_test_freeze(
            namespace.frozen_config,
            dataset_root=namespace.dataset_root,
            model_family=family,
            evaluation_mode=evaluation_mode,
            mode=mode,
            model_id=model_id,
            model_root=namespace.model_root,
            model_config=namespace.model_config,
            checkpoint=namespace.checkpoint,
            seed=namespace.seed if family == "transformer" else None,
        )

    checksum = precomputed_dataset_checksum(namespace.dataset_root)
    if family == "lightgbm":
        model, model_metadata = load_clean_model_suite(
            namespace.model_root,
            namespace.model_config,
            mode,
            checksum,
        )
        checkpoint_hash = None
        actual_seed = None
    else:
        model, normalization, checkpoint_metadata, checkpoint_hash = (
            load_transformer_for_evaluation(
                namespace.checkpoint,
                mode,
                checksum,
                device=namespace.device,
                expected_seed=namespace.seed,
            )
        )
        model_metadata = {
            "checkpoint_schema_version": checkpoint_metadata["schema_version"],
            "model_config": checkpoint_metadata["model_config"],
            "training_config": checkpoint_metadata["training_config"],
        }
        actual_seed = int(checkpoint_metadata["seed"])

    charts = load_selected_evaluation_charts(
        namespace.dataset_root, namespace.split, mode
    )
    if family == "lightgbm":
        evaluator = {
            "teacher_forced": evaluate_lightgbm_teacher_forced,
            "cold_start": evaluate_lightgbm_cold_start,
            "realistic": evaluate_lightgbm_realistic,
        }[evaluation_mode]
        result = evaluator(
            charts,
            model,
            split=namespace.split,
            model_id=model_id,
            seed=None,
        )
    else:
        evaluator = {
            "teacher_forced": evaluate_transformer_teacher_forced,
            "cold_start": evaluate_transformer_cold_start,
            "realistic": evaluate_transformer_realistic,
        }[evaluation_mode]
        result = evaluator(
            charts,
            model,
            normalization,
            split=namespace.split,
            model_id=model_id,
            seed=actual_seed,
        )

    metadata = {
        "model_family": family,
        "evaluation_mode": evaluation_mode,
        "split": namespace.split,
        "mode": mode,
        "model_id": model_id,
        "seed": actual_seed,
        "device": namespace.device if family == "transformer" else "cpu",
        "dataset": {
            "root": _portable_path(namespace.dataset_root),
            "checksum": checksum,
        },
        "model": model_metadata,
        "checkpoint_sha256": checkpoint_hash,
        "evaluation_revision": evaluation_revision(),
        "evaluation_schema_version": SCHEMA_VERSION,
        "prediction_schema_sha256": _prediction_schema_sha256(),
        **result.metadata,
    }
    artifact = write_evaluation(
        result,
        namespace.output_root,
        metadata=metadata,
        rebuild=namespace.rebuild,
    )
    print(
        json.dumps(
            {
                "chart_count": artifact["chart_count"],
                "evaluation_mode": evaluation_mode,
                "model_family": family,
                "predictions_sha256": artifact["predictions_sha256"],
                "record_count": artifact["record_count"],
                "split": namespace.split,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
