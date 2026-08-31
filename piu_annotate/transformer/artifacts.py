"""Deterministic primitives shared by limb-use artifact builders."""

from dataclasses import dataclass
from datetime import date, datetime
import hashlib
from pathlib import Path
import shutil


IDENTITY_COLUMNS = ("Time", "Beat", "Line", "Line with active holds")


@dataclass(frozen=True)
class MaskedLabel:
    row_idx: int
    limb_idx: int
    symbol: str


def chart_input_hash(df):
    """Hash the chart fields that identify an unannotated chart input."""
    payload = df.loc[:, IDENTITY_COLUMNS].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def annotation_hash(df):
    """Hash chart identity fields together with limb annotations."""
    columns = (*IDENTITY_COLUMNS, "Limb annotation")
    payload = df.loc[:, columns].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_revision_date(path):
    """Return the revision date encoded in a source chart's parent directory."""
    path = Path(path)
    if path.parent.name == "piucenter-manual-090624":
        return date(2024, 9, 6)
    return datetime.strptime(path.parent.name, "%m%d%y").date()


def choose_canonical(paths):
    """Choose the newest source revision, breaking ties by path string."""
    return max(paths, key=lambda path: (source_revision_date(path), str(path)))


def mask_special_labels(df):
    """Replace only unsupported e/h labels and record their exact positions."""
    masked = df.copy(deep=True)
    audit = []
    labels = masked["Limb annotation"]

    for row_idx, label in enumerate(labels):
        if not isinstance(label, str):
            continue
        replacement = []
        for limb_idx, symbol in enumerate(label):
            if symbol in {"e", "h"}:
                audit.append(MaskedLabel(row_idx, limb_idx, symbol))
                replacement.append("?")
            else:
                replacement.append(symbol)
        masked.iloc[row_idx, masked.columns.get_loc("Limb annotation")] = "".join(replacement)

    return masked, audit


def _validate_sibling_directories(staged, output):
    staged_input = Path(staged)
    output_input = Path(output)
    if output_input.name in {"", ".", ".."}:
        raise ValueError("output must name a directory, not a root or parent path")
    if staged_input.is_symlink() or output_input.is_symlink():
        raise ValueError("staged and output must not be symbolic links")

    try:
        staged_parent = staged_input.parent.resolve(strict=True)
        output_parent = output_input.parent.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError("staged and output parents must exist") from error

    staged_path = staged_parent / staged_input.name
    output_path = output_parent / output_input.name
    if not staged_path.is_dir():
        raise ValueError("staged must be an existing directory")
    if staged_parent != output_parent:
        raise ValueError("staged and output must be sibling directories")
    if staged_path == output_path:
        raise ValueError("staged and output must be different directories")
    return staged_path, output_path


def atomic_replace_directory(staged, output, rebuild):
    """Install a sibling staged directory, preserving output unless rebuilding."""
    staged_path, output_path = _validate_sibling_directories(staged, output)
    if not output_path.exists():
        staged_path.rename(output_path)
        return
    if not rebuild:
        raise FileExistsError(f"output already exists: {output_path}")
    if not output_path.is_dir():
        raise ValueError("output must be a directory")

    backup_path = output_path.with_name(f".{output_path.name}.backup")
    if backup_path.exists() or backup_path.is_symlink():
        raise FileExistsError(f"backup already exists: {backup_path}")

    output_path.rename(backup_path)
    try:
        staged_path.rename(output_path)
    except BaseException:
        backup_path.rename(output_path)
        raise
    shutil.rmtree(backup_path)
