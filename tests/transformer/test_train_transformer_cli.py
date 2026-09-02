import json
import builtins
import hashlib
import os
from pathlib import Path

import pandas as pd
import pytest

from cli.limbuse.train_transformer import _training_device, main
from piu_annotate.transformer.dataset import (
    DatasetBuildConfig,
    ManifestSequenceDataset,
    build_canonical_dataset,
    dataset_checksum,
    fit_normalization,
    load_manifest_split,
    precomputed_dataset_checksum,
)
import piu_annotate.transformer.training as training


def _write_source(path, index):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Time": [1.0 + index, 2.0 + index],
            "Beat": [1.0, 2.0],
            "Line": ["`10000", "`00001"],
            "Line with active holds": ["`10000", "`00001"],
            "Comment": ["", ""],
            "Limb annotation": ["l", "r"],
            "Metadata": [
                json.dumps(
                    {"TITLE": f"Song {index}", "ARTIST": "Artist", "METER": "10"}
                ),
                "",
            ],
        }
    ).to_csv(path, index=False)


@pytest.fixture
def tiny_canonical_dataset(tmp_path):
    source = tmp_path / "source"
    for index in range(4):
        _write_source(source / "010126" / f"song_{index}_S10.csv", index)
    output = tmp_path / "dataset"
    build_canonical_dataset(
        DatasetBuildConfig(source, output, seed=17, ratios=(0.5, 0.25, 0.25))
    )
    return output


@pytest.fixture
def forbid_test_chart_access(tiny_canonical_dataset, monkeypatch):
    forbidden = (tiny_canonical_dataset / "charts" / "test").resolve()
    expected_identity = dataset_checksum(tiny_canonical_dataset)
    real_open = builtins.open
    real_path_open = Path.open
    real_stat = os.stat
    real_lstat = os.lstat

    def is_forbidden(value):
        if isinstance(value, int):
            return False
        try:
            candidate = Path(os.fspath(value)).absolute()
            candidate.relative_to(forbidden)
            return True
        except (TypeError, ValueError):
            return False

    def guarded_open(file, *args, **kwargs):
        if is_forbidden(file):
            raise AssertionError(f"training touched test chart: {file}")
        return real_open(file, *args, **kwargs)

    def guarded_path_open(path, *args, **kwargs):
        if is_forbidden(path):
            raise AssertionError(f"training touched test chart: {path}")
        return real_path_open(path, *args, **kwargs)

    def guarded_stat(path, *args, **kwargs):
        if is_forbidden(path):
            raise AssertionError(f"training statted test chart: {path}")
        return real_stat(path, *args, **kwargs)

    def guarded_lstat(path, *args, **kwargs):
        if is_forbidden(path):
            raise AssertionError(f"training lstatted test chart: {path}")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(os, "stat", guarded_stat)
    monkeypatch.setattr(os, "lstat", guarded_lstat)
    return forbidden, expected_identity


def test_training_identity_and_selected_manifest_never_access_test_chart_files(
    tiny_canonical_dataset, forbid_test_chart_access
):
    _, expected = forbid_test_chart_access

    assert precomputed_dataset_checksum(tiny_canonical_dataset) == expected
    selected = load_manifest_split(tiny_canonical_dataset, "train", "singles")
    assert set(selected["split"]) == {"train"}
    dataset = ManifestSequenceDataset(tiny_canonical_dataset, "train", "singles")
    stats = fit_normalization([dataset[index] for index in range(len(dataset))])
    assert len(stats.mean) == 4


def _refresh_manifest_checksum(dataset_root: Path) -> None:
    manifest = dataset_root / "manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    checksum_path = dataset_root / "checksums.sha256"
    lines = checksum_path.read_text().splitlines()
    matches = [index for index, line in enumerate(lines) if line.endswith("  manifest.csv")]
    assert len(matches) == 1
    lines[matches[0]] = f"{digest}  manifest.csv"
    checksum_path.write_text("\n".join(lines) + "\n")


def test_training_metadata_rejects_manifest_bytes_not_bound_by_checksum(
    tiny_canonical_dataset,
):
    manifest_path = tiny_canonical_dataset / "manifest.csv"
    manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="manifest.csv checksum"):
        precomputed_dataset_checksum(tiny_canonical_dataset)
    with pytest.raises(ValueError, match="manifest.csv checksum"):
        load_manifest_split(tiny_canonical_dataset, "train", "singles")


def test_malicious_train_row_pointing_to_test_is_rejected_before_test_access(
    tiny_canonical_dataset, forbid_test_chart_access
):
    _, original_identity = forbid_test_chart_access
    manifest_path = tiny_canonical_dataset / "manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    train_index = manifest.query("split == 'train' and mode == 'singles'").index[0]
    test_path = manifest.query("split == 'test' and mode == 'singles'").iloc[0][
        "canonical_path"
    ]
    manifest.loc[train_index, "canonical_path"] = test_path
    manifest.to_csv(manifest_path, index=False, lineterminator="\n")
    _refresh_manifest_checksum(tiny_canonical_dataset)

    assert precomputed_dataset_checksum(tiny_canonical_dataset) != original_identity
    with pytest.raises(ValueError, match="charts/train/singles"):
        load_manifest_split(tiny_canonical_dataset, "train", "singles")


def test_train_chart_symlink_to_test_is_rejected_without_touching_target(
    tiny_canonical_dataset, forbid_test_chart_access
):
    manifest = pd.read_csv(
        tiny_canonical_dataset / "manifest.csv", keep_default_na=False
    )
    train_relative = manifest.query("split == 'train' and mode == 'singles'").iloc[0][
        "canonical_path"
    ]
    test_relative = manifest.query("split == 'test' and mode == 'singles'").iloc[0][
        "canonical_path"
    ]
    train_path = tiny_canonical_dataset / train_relative
    train_path.unlink()
    train_path.symlink_to(tiny_canonical_dataset / test_relative)

    with pytest.raises(ValueError, match="symbolic link"):
        load_manifest_split(tiny_canonical_dataset, "train", "singles")


def test_cli_help_lists_only_the_training_surface(capsys):
    with pytest.raises(SystemExit, match="0"):
        main(["--help"])

    help_text = capsys.readouterr().out
    for argument in (
        "--dataset_root",
        "--output_root",
        "--singles_or_doubles",
        "--seed",
        "--device",
        "--resume",
        "--smoke_batches",
    ):
        assert argument in help_text


def test_cli_rejects_negative_seed_during_argument_parsing(capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["--seed", "-1", "--device", "cpu"])
    assert "nonnegative" in capsys.readouterr().err


def test_cuda_validation_queries_the_explicit_selected_device(monkeypatch):
    active = []
    queries = []
    names = {
        1: "NVIDIA L40S",
        3: "NVIDIA A100-SXM4-80GB",
        4: "NVIDIA A100-SXM4-80GB",
    }

    class SelectedDevice:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            active.append(self.index)

        def __exit__(self, *args):
            active.pop()

    def selected_index(value):
        return value.index if hasattr(value, "index") else value

    def get_name(value):
        index = selected_index(value)
        queries.append(("name", index, tuple(active)))
        return names[index]

    def get_capability(value):
        index = selected_index(value)
        queries.append(("capability", index, tuple(active)))
        return (8, 0) if index in {3, 4} else (8, 9)

    def bf16_supported():
        queries.append(("bf16", active[-1], tuple(active)))
        return active[-1] in {3, 4}

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 5)
    monkeypatch.setattr("torch.cuda.device", SelectedDevice)
    monkeypatch.setattr("torch.cuda.get_device_name", get_name)
    monkeypatch.setattr("torch.cuda.get_device_capability", get_capability)
    monkeypatch.setattr("torch.cuda.is_bf16_supported", bf16_supported)

    assert _training_device("cuda:4").index == 4
    assert {kind for kind, index, selected in queries if index == 4} == {
        "name",
        "capability",
        "bf16",
    }
    assert all(selected == (index,) for _, index, selected in queries)
    with pytest.raises(RuntimeError, match="A100"):
        _training_device("cuda:1")
    # CUDA can omit a display-only physical GPU and renumber the remaining
    # compute devices, so logical index 3 is valid when it identifies an A100.
    assert _training_device("cuda:3").index == 3


def test_tiny_cpu_cli_smoke_writes_reloadable_best_and_last(
    tiny_canonical_dataset,
    forbid_test_chart_access,
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / "artifacts" / "transformers" / "smoke"

    status = main(
        [
            "--dataset_root",
            str(tiny_canonical_dataset),
            "--output_root",
            str(output),
            "--singles_or_doubles",
            "singles",
            "--seed",
            "19",
            "--device",
            "cpu",
            "--smoke_batches",
            "1",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert status == 0
    assert payload["epochs_completed"] == 1
    assert payload["global_step"] == 1
    assert (output / "best.pt").is_file()
    assert (output / "last.pt").is_file()
    assert (output / "history.csv").is_file()
