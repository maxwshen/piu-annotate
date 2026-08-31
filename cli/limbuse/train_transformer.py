"""Train one leak-free limb-use transformer from canonical train/val splits."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import torch

from piu_annotate.transformer.dataset import (
    LengthBucketBatchSampler,
    ManifestSequenceDataset,
    collate_sequences,
    fit_normalization,
    precomputed_dataset_checksum,
)
from piu_annotate.transformer.model import LimbTransformer, LimbTransformerConfig
from piu_annotate.transformer.training import (
    TrainingConfig,
    seed_everything,
    train_model,
)


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _positive_int(value: str) -> int:
    parsed = _nonnegative_int(value)
    if parsed == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _training_device(value: str) -> torch.device:
    try:
        device = torch.device(value)
    except RuntimeError as error:
        raise ValueError(f"invalid training device: {value!r}") from error
    if device.type == "cpu":
        if value != "cpu":
            raise ValueError("CPU training device must be exactly 'cpu'")
        return device
    if device.type != "cuda" or device.index is None:
        raise ValueError("CUDA training requires an explicit device such as cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")
    if device.index < 0 or device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index is unavailable: {device.index}")
    with torch.cuda.device(device.index):
        name = torch.cuda.get_device_name(device)
        capability = torch.cuda.get_device_capability(device)
        bf16_supported = torch.cuda.is_bf16_supported()
        if device.index == 3:
            raise RuntimeError(
                "cuda:3 is reserved for the host display and must not be used for A100 training"
            )
        if "A100" not in name.upper():
            raise RuntimeError(
                f"CUDA transformer training requires an A100; cuda:{device.index} is {name}"
            )
        if capability != (8, 0):
            raise RuntimeError(
                f"selected A100 has unexpected CUDA capability {capability!r}"
            )
        if not bf16_supported:
            raise RuntimeError("selected A100 does not report BF16 support")
    return device


def _sequences(dataset: ManifestSequenceDataset):
    return [dataset[index] for index in range(len(dataset))]


def _loader(sequences, stats, config: TrainingConfig, seed: int, *, shuffle: bool):
    sampler = LengthBucketBatchSampler(
        [len(sequence) for sequence in sequences],
        config.max_batch_tokens,
        seed=seed,
        shuffle=shuffle,
    )
    return torch.utils.data.DataLoader(
        sequences,
        batch_sampler=sampler,
        collate_fn=partial(collate_sequences, stats=stats),
        num_workers=0,
        pin_memory=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=Path("artifacts/limbuse-dataset-v1"),
    )
    parser.add_argument("--output_root", type=Path)
    parser.add_argument(
        "--singles_or_doubles",
        choices=("singles", "doubles"),
        default="singles",
    )
    parser.add_argument("--seed", type=_nonnegative_int, default=260831)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke_batches", type=_positive_int)
    namespace = parser.parse_args(argv)

    device = _training_device(namespace.device)
    config = TrainingConfig()
    output_root = namespace.output_root or Path(
        "artifacts/transformers/260831-v1"
    ) / namespace.singles_or_doubles / str(namespace.seed)
    train_dataset = ManifestSequenceDataset(
        namespace.dataset_root, "train", namespace.singles_or_doubles
    )
    validation_dataset = ManifestSequenceDataset(
        namespace.dataset_root, "val", namespace.singles_or_doubles
    )
    train_sequences = _sequences(train_dataset)
    validation_sequences = _sequences(validation_dataset)
    # This is intentionally the only normalization fit in the command.
    normalization_stats = fit_normalization(train_sequences)
    train_loader = _loader(
        train_sequences, normalization_stats, config, namespace.seed, shuffle=True
    )
    validation_loader = _loader(
        validation_sequences,
        normalization_stats,
        config,
        namespace.seed,
        shuffle=False,
    )
    checksum = precomputed_dataset_checksum(namespace.dataset_root)
    seed_everything(namespace.seed)
    model = LimbTransformer(LimbTransformerConfig(namespace.singles_or_doubles))
    result = train_model(
        model,
        train_loader,
        validation_loader,
        normalization_stats,
        checksum,
        namespace.seed,
        output_root,
        device=device,
        config=config,
        resume=namespace.resume,
        smoke_batches=namespace.smoke_batches,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
