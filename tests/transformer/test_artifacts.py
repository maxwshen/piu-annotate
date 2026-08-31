from datetime import date
import json
from pathlib import Path

import pandas as pd
import pytest

import piu_annotate.transformer as transformer
from piu_annotate.transformer import artifacts
from piu_annotate.transformer.artifacts import (
    annotation_hash,
    atomic_replace_directory,
    chart_input_hash,
    choose_canonical,
    mask_special_labels,
    source_revision_date,
)


def test_input_hash_ignores_annotations(write_chart):
    a = pd.read_csv(write_chart("092124/chart.csv", ("l", "r")), keep_default_na=False)
    b = pd.read_csv(write_chart("101824/chart.csv", ("r", "l")), keep_default_na=False)

    assert chart_input_hash(a) == chart_input_hash(b)


def test_annotation_hash_changes_when_annotation_changes(write_chart):
    a = pd.read_csv(write_chart("092124/chart.csv", ("l", "r")), keep_default_na=False)
    b = pd.read_csv(write_chart("101824/chart.csv", ("r", "l")), keep_default_na=False)

    assert annotation_hash(a) != annotation_hash(b)


def test_choose_canonical_uses_newest_revision(write_chart):
    old = write_chart("piucenter-manual-090624/chart.csv")
    new = write_chart("101824/chart.csv")

    assert choose_canonical([new, old]) == new


def test_choose_canonical_breaks_equal_revision_dates_by_path_string(write_chart):
    first = write_chart("101824/a.csv")
    last = write_chart("101824/z.csv")

    assert choose_canonical([first, last]) == last


def test_transformer_package_reexports_artifact_api():
    assert transformer.MaskedLabel is artifacts.MaskedLabel
    assert transformer.atomic_replace_directory is artifacts.atomic_replace_directory
    assert transformer.chart_input_hash is artifacts.chart_input_hash


def test_source_revision_date_treats_manual_export_as_september_sixth(write_chart):
    path = write_chart("piucenter-manual-090624/chart.csv")

    assert source_revision_date(path) == date(2024, 9, 6)


def test_mask_special_labels_preserves_positions_and_audit_symbols():
    labels = pd.DataFrame({"Limb annotation": ["lerh?", "erhl"]})

    masked, audit = mask_special_labels(labels)

    assert masked["Limb annotation"].tolist() == ["l?r??", "?r?l"]
    assert [(x.row_idx, x.limb_idx, x.symbol) for x in audit] == [
        (0, 1, "e"),
        (0, 3, "h"),
        (1, 0, "e"),
        (1, 2, "h"),
    ]
    assert labels["Limb annotation"].tolist() == ["lerh?", "erhl"]


def test_atomic_replace_directory_refuses_existing_output_without_rebuild(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")

    with pytest.raises(FileExistsError):
        atomic_replace_directory(staged, output, rebuild=False)

    assert (staged / "new.txt").read_text() == "new"
    assert (output / "old.txt").read_text() == "old"


def test_atomic_replace_directory_installs_staged_directory_and_removes_backup(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")

    atomic_replace_directory(staged, output, rebuild=True)

    assert not staged.exists()
    assert (output / "new.txt").read_text() == "new"
    assert not (output / "old.txt").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["output"]


def test_atomic_replace_cleanup_failure_is_committed_with_recoverable_backup(
    tmp_path, monkeypatch
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    original_rmtree = artifacts.shutil.rmtree
    failed = False

    def fail_first_backup_cleanup(path, *args, **kwargs):
        nonlocal failed
        if Path(path).name == backup.name and not failed:
            failed = True
            raise KeyboardInterrupt("injected committed cleanup interruption")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(artifacts.shutil, "rmtree", fail_first_backup_cleanup)

    result = atomic_replace_directory(staged, output, rebuild=True)

    assert result.committed is True
    assert result.cleanup_pending is True
    assert result.backup_path == backup
    assert (output / "new.txt").read_text() == "new"
    assert (backup / "old.txt").read_text() == "old"
    owner_metadata = json.loads(owner.read_text(encoding="utf-8"))
    backup_stat = backup.stat()
    assert owner_metadata == {
        "backup_dev": backup_stat.st_dev,
        "backup_ino": backup_stat.st_ino,
        "backup_name": ".output.backup",
        "output_name": "output",
        "version": 1,
    }

    next_staged = tmp_path / "next-staged"
    next_staged.mkdir()
    (next_staged / "newer.txt").write_text("newer")
    next_result = atomic_replace_directory(next_staged, output, rebuild=True)

    assert next_result.committed is True
    assert next_result.cleanup_pending is False
    assert next_result.backup_path is None
    assert (output / "newer.txt").read_text() == "newer"
    assert not backup.exists()
    assert not owner.exists()


def test_atomic_replace_recovers_only_an_owned_backup_when_output_is_absent(
    tmp_path, monkeypatch
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    original_rmtree = artifacts.shutil.rmtree

    def preserve_backup(path, *args, **kwargs):
        if Path(path).name == backup.name:
            raise OSError("injected committed cleanup failure")
        return original_rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(artifacts.shutil, "rmtree", preserve_backup)
        result = atomic_replace_directory(staged, output, rebuild=True)
    assert result.cleanup_pending is True
    assert owner.is_file()

    original_rmtree(output)
    retry = tmp_path / "retry"
    retry.mkdir()
    (retry / "retry.txt").write_text("retry")

    with pytest.raises(FileExistsError, match="recovered output"):
        atomic_replace_directory(retry, output, rebuild=False)

    assert (output / "old.txt").read_text() == "old"
    assert (retry / "retry.txt").read_text() == "retry"
    assert not backup.exists()
    assert not owner.exists()


@pytest.mark.parametrize("output_present", [False, True])
def test_atomic_replace_refuses_unknown_backup_without_owner_sidecar(
    tmp_path, output_present
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    staged.mkdir()
    backup.mkdir()
    (staged / "new.txt").write_text("new")
    (backup / "unknown.txt").write_text("unknown")
    if output_present:
        output.mkdir()
        (output / "old.txt").write_text("old")

    with pytest.raises(RuntimeError, match="ownership sidecar"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (staged / "new.txt").read_text() == "new"
    assert (backup / "unknown.txt").read_text() == "unknown"
    if output_present:
        assert (output / "old.txt").read_text() == "old"
    else:
        assert not output.exists()


def test_atomic_replace_refuses_malformed_backup_owner_sidecar(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    backup.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    (backup / "unknown.txt").write_text("unknown")
    owner.write_text("not-json\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="invalid backup ownership sidecar"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (output / "old.txt").read_text() == "old"
    assert (backup / "unknown.txt").read_text() == "unknown"
    assert owner.read_text(encoding="utf-8") == "not-json\n"


def test_atomic_replace_refuses_orphan_backup_owner_sidecar(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    owner.write_text("{}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="sidecar exists without its backup"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (staged / "new.txt").read_text() == "new"
    assert (output / "old.txt").read_text() == "old"
    assert owner.read_text(encoding="utf-8") == "{}\n"


def test_sidecar_creation_failure_preserves_evidence_until_backup_recovery(
    tmp_path, monkeypatch
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    original_rename = artifacts.os.rename

    def fail_sidecar_write(descriptor, payload):
        raise OSError("injected sidecar write failure")

    def fail_backup_recovery(source, target, *args, **kwargs):
        if Path(source).name == backup.name and Path(target).name == output.name:
            raise OSError("injected backup recovery failure")
        return original_rename(source, target, *args, **kwargs)

    monkeypatch.setattr(artifacts, "_write_all", fail_sidecar_write)
    monkeypatch.setattr(artifacts.os, "rename", fail_backup_recovery)

    with pytest.raises(OSError, match="injected backup recovery failure"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert not output.exists()
    assert (backup / "old.txt").read_text() == "old"
    assert owner.is_file()
    assert (staged / "new.txt").read_text() == "new"


def test_sidecar_creation_never_overwrites_a_raced_foreign_entry(
    tmp_path, monkeypatch
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    original_open = artifacts.os.open
    planted = False

    def plant_before_owner_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal planted
        if path == owner.name and not planted:
            planted = True
            owner.write_text("foreign\n", encoding="utf-8")
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(artifacts.os, "open", plant_before_owner_open)

    with pytest.raises(FileExistsError):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (output / "old.txt").read_text() == "old"
    assert (staged / "new.txt").read_text() == "new"
    assert not backup.exists()
    assert owner.read_text(encoding="utf-8") == "foreign\n"


def test_atomic_replace_refuses_backup_owner_inode_mismatch(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    backup.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    (backup / "unknown.txt").write_text("unknown")
    backup_stat = backup.stat()
    owner.write_text(
        json.dumps(
            {
                "backup_dev": backup_stat.st_dev,
                "backup_ino": backup_stat.st_ino + 1,
                "backup_name": ".output.backup",
                "output_name": "output",
                "version": 1,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="does not match backup inode"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (output / "old.txt").read_text() == "old"
    assert (backup / "unknown.txt").read_text() == "unknown"
    assert owner.is_file()


def test_atomic_replace_never_follows_a_backup_symlink(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    outside = tmp_path / "outside"
    backup = tmp_path / ".output.backup"
    owner = tmp_path / ".output.backup-owner.json"
    staged.mkdir()
    output.mkdir()
    outside.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    (outside / "keep.txt").write_text("keep")
    backup.symlink_to(outside, target_is_directory=True)
    outside_stat = outside.stat()
    owner.write_text(
        json.dumps(
            {
                "backup_dev": outside_stat.st_dev,
                "backup_ino": outside_stat.st_ino,
                "backup_name": ".output.backup",
                "output_name": "output",
                "version": 1,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="backup must be a directory, not a link"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (output / "old.txt").read_text() == "old"
    assert (outside / "keep.txt").read_text() == "keep"
    assert backup.is_symlink()
    assert owner.is_file()


def test_atomic_replace_directory_restores_output_when_install_rename_fails(
    tmp_path, monkeypatch
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    original_rename = artifacts.os.rename

    def fail_only_staged_install(source, target, *args, **kwargs):
        if Path(source).name == staged.name and Path(target).name == output.name:
            raise OSError("injected staged install failure")
        return original_rename(source, target, *args, **kwargs)

    monkeypatch.setattr(artifacts.os, "rename", fail_only_staged_install)

    with pytest.raises(OSError, match="injected staged install failure"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (staged / "new.txt").read_text() == "new"
    assert (output / "old.txt").read_text() == "old"
    assert not backup.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["output", "staged"]


def test_atomic_replace_directory_rejects_a_root_output(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()

    with pytest.raises(ValueError):
        atomic_replace_directory(staged, tmp_path.anchor, rebuild=False)
