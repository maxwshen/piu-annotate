import json

import pandas as pd
import pytest

from cli.limbuse.train_transformer import main
from piu_annotate.transformer.dataset import DatasetBuildConfig, build_canonical_dataset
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
        DatasetBuildConfig(source, output, seed=17, ratios=(0.5, 0.5, 0.0))
    )
    return output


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


def test_tiny_cpu_cli_smoke_writes_reloadable_best_and_last(
    tiny_canonical_dataset, tmp_path, monkeypatch, capsys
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
