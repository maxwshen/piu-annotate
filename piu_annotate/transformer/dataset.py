"""Build and verify the canonical limb-use dataset snapshot."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

import numpy as np
import pandas as pd

from .artifacts import (
    annotation_hash,
    atomic_replace_directory,
    chart_input_hash,
    choose_canonical,
    mask_special_labels,
)


SCHEMA_VERSION = "limbuse-canonical-dataset-v1"
DEFAULT_RATIOS = (0.70, 0.15, 0.15)
REQUIRED_COLUMNS = (
    "Time",
    "Beat",
    "Line",
    "Line with active holds",
    "Limb annotation",
)
MANIFEST_COLUMNS = (
    "chart_id",
    "input_hash",
    "annotation_hash",
    "source_path",
    "canonical_path",
    "song_group_id",
    "song_group_basis",
    "song_group_raw",
    "song_group_value",
    "split",
    "mode",
    "level",
    "level_band",
    "row_count",
    "arrow_count",
    "annotation_count",
    "masked_label_count",
)
DUPLICATE_COLUMNS = (
    "chart_id",
    "input_hash",
    "annotation_hash",
    "source_path",
    "representative_source_path",
)
CONFLICT_COLUMNS = (
    "chart_id",
    "input_hash",
    "source_path",
    "annotation_hash",
    "selected",
    "label_disagreement_count",
)
MASKED_COLUMNS = (
    "chart_id",
    "source_path",
    "row_idx",
    "limb_idx",
    "arrow_pos",
    "original_symbol",
    "is_downpress",
    "split",
)


@dataclass(frozen=True)
class DatasetBuildConfig:
    source_root: Path
    output_root: Path
    seed: int = 260831
    ratios: tuple[float, float, float] = DEFAULT_RATIOS
    rebuild: bool = False

    def __post_init__(self):
        object.__setattr__(self, "source_root", Path(self.source_root))
        object.__setattr__(self, "output_root", Path(self.output_root))
        ratios = tuple(float(value) for value in self.ratios)
        if len(ratios) != 3:
            raise ValueError("ratios must contain train, validation, and test values")
        if any(not math.isfinite(value) or value < 0 for value in ratios):
            raise ValueError("ratios must be finite and nonnegative")
        if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("ratios must sum to 1")
        object.__setattr__(self, "ratios", ratios)


@dataclass(frozen=True)
class _SourceChart:
    path: Path
    source_path: str
    frame: pd.DataFrame
    metadata: dict
    input_hash: str
    annotation_hash: str
    mode: str
    level: int
    arrow_count: int


def assign_group_splits(
    group_ids,
    seed: int,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
) -> dict[str, str]:
    """Assign immutable song groups to deterministic train/val/test splits.

    Counts use Python ``round`` independently for train and validation, so
    small datasets may legitimately have empty validation or test splits.
    """
    ratios = tuple(float(value) for value in ratios)
    if len(ratios) != 3 or any(value < 0 for value in ratios):
        raise ValueError("ratios must contain three nonnegative values")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("ratios must sum to 1")
    ordered = sorted(set(group_ids))
    permutation = np.random.default_rng(seed).permutation(len(ordered))
    shuffled = [ordered[index] for index in permutation]
    train_end = round(ratios[0] * len(shuffled))
    val_end = train_end + round(ratios[1] * len(shuffled))
    return {
        group_id: (
            "train" if index < train_end else "val" if index < val_end else "test"
        )
        for index, group_id in enumerate(shuffled)
    }


def _path_is_below(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def _discover_sources(source_root: Path, output_root: Path) -> list[Path]:
    output = output_root.absolute()
    generated_roots = (
        output,
        output.with_name(f"{output.name}.staging"),
        output.with_name(f".{output.name}.backup"),
    )
    resolved_generated_roots = tuple(root.resolve() for root in generated_roots)
    discovered = []
    for path in source_root.rglob("*.csv"):
        relative = path.relative_to(source_root)
        if "exclude" in relative.parts:
            continue
        if any(_path_is_below(path.absolute(), root) for root in generated_roots):
            continue
        resolved = path.resolve()
        if not _path_is_below(resolved, source_root):
            raise _chart_error(
                relative.as_posix(),
                f"source path resolves outside source root: {resolved}",
            )
        if any(
            _path_is_below(resolved, root) for root in resolved_generated_roots
        ):
            continue
        discovered.append(path)
    return sorted(discovered, key=lambda path: path.relative_to(source_root).as_posix())


def _chart_error(source_path: str, message: str) -> ValueError:
    return ValueError(f"invalid chart {source_path}: {message}")


def _parse_level(metadata: dict, source_path: str) -> int:
    meter = metadata.get("METER")
    if meter not in (None, ""):
        text = str(meter).strip()
        if not re.fullmatch(r"\d+", text):
            raise _chart_error(source_path, f"chart level METER is not an integer: {meter!r}")
        level = int(text)
    else:
        match = re.search(r"(?:^|[_\s-])(?:HD|S|D)(\d+)(?:[_\s-]|$)", Path(source_path).stem, re.I)
        if match is None:
            raise _chart_error(source_path, "chart level is missing from metadata and filename")
        level = int(match.group(1))
    if not 1 <= level <= 99:
        raise _chart_error(source_path, f"chart level must be in [1, 99], got {level}")
    return level


def _validate_chart(path: Path, source_root: Path) -> _SourceChart:
    source_path = path.relative_to(source_root).as_posix()
    try:
        frame = pd.read_csv(path, keep_default_na=False)
    except Exception as error:
        raise _chart_error(source_path, f"could not read CSV: {error}") from error
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise _chart_error(source_path, f"missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise _chart_error(source_path, "CSV has no chart rows")

    for column in ("Time", "Beat"):
        try:
            numeric = pd.to_numeric(frame[column], errors="raise")
        except Exception as error:
            raise _chart_error(source_path, f"{column} must be numeric") from error
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise _chart_error(source_path, f"{column} must contain only finite values")

    widths = set()
    arrow_count = 0
    line_symbols = set("`0123")
    active_symbols = set("`01234")
    annotation_symbols = set("lreh?")
    for row_idx, row in frame.iterrows():
        line = row["Line"]
        active = row["Line with active holds"]
        annotation = row["Limb annotation"]
        if not isinstance(line, str) or not line.startswith("`"):
            raise _chart_error(source_path, f"row {row_idx}: Line must start with `")
        if len(line) not in (6, 11):
            raise _chart_error(
                source_path, f"row {row_idx}: Line width must be 6 or 11, got {len(line)}"
            )
        if not isinstance(active, str) or not active.startswith("`"):
            raise _chart_error(
                source_path, f"row {row_idx}: Line with active holds must start with `"
            )
        if len(active) != len(line):
            raise _chart_error(
                source_path,
                f"row {row_idx}: Line with active holds width {len(active)} does not match Line width {len(line)}",
            )
        if not set(line).issubset(line_symbols):
            illegal = "".join(sorted(set(line) - line_symbols))
            raise _chart_error(source_path, f"row {row_idx}: illegal Line symbols: {illegal}")
        if not set(active).issubset(active_symbols):
            illegal = "".join(sorted(set(active) - active_symbols))
            raise _chart_error(
                source_path,
                f"row {row_idx}: illegal Line with active holds symbols: {illegal}",
            )
        if not isinstance(annotation, str):
            raise _chart_error(source_path, f"row {row_idx}: Limb annotation must be text")
        if not set(annotation).issubset(annotation_symbols):
            illegal = "".join(sorted(set(annotation) - annotation_symbols))
            raise _chart_error(
                source_path, f"row {row_idx}: illegal Limb annotation symbols: {illegal}"
            )
        active_count = sum(symbol != "0" for symbol in active[1:])
        if annotation and len(annotation) != active_count:
            raise _chart_error(
                source_path,
                f"row {row_idx}: Limb annotation width {len(annotation)} does not match {active_count} active arrows",
            )
        widths.add(len(line))
        arrow_count += active.count("1") + active.count("2")
    if len(widths) != 1:
        raise _chart_error(source_path, "chart mixes singles and doubles line widths")
    mode = "singles" if widths == {6} else "doubles"
    if arrow_count == 0:
        raise _chart_error(source_path, "no downpress prediction coordinates")

    metadata_cells = (
        [
            value.strip()
            for value in frame["Metadata"]
            if isinstance(value, str) and value.strip()
        ]
        if "Metadata" in frame.columns
        else []
    )
    if len(metadata_cells) > 1:
        raise _chart_error(
            source_path,
            f"Metadata must contain at most one nonempty JSON object, got {len(metadata_cells)}",
        )
    try:
        metadata = json.loads(metadata_cells[0]) if metadata_cells else {}
    except json.JSONDecodeError as error:
        raise _chart_error(source_path, f"metadata is not valid JSON: {error.msg}") from error
    if not isinstance(metadata, dict):
        raise _chart_error(source_path, "metadata JSON must be an object")
    level = _parse_level(metadata, source_path)

    try:
        input_digest = chart_input_hash(frame)
        annotation_digest = annotation_hash(frame)
    except Exception as error:
        raise _chart_error(source_path, f"could not hash normalized chart fields: {error}") from error
    return _SourceChart(
        path=path,
        source_path=source_path,
        frame=frame,
        metadata=metadata,
        input_hash=input_digest,
        annotation_hash=annotation_digest,
        mode=mode,
        level=level,
        arrow_count=arrow_count,
    )


def _normalize_group_value(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    normalized = re.sub(r"[\W_]+", "-", normalized, flags=re.UNICODE)
    return normalized.strip("-_")


def _song_group(chart: _SourceChart) -> tuple[str, str, str, str]:
    metadata = chart.metadata
    ssc_file = str(metadata.get("ssc_file", "")).strip()
    if ssc_file:
        basis = "ssc_basename"
        raw = ssc_file.replace("\\", "/").rsplit("/", 1)[-1]
    else:
        title = str(metadata.get("TITLE", "")).strip()
        artist = str(metadata.get("ARTIST", "")).strip()
        if title and artist:
            basis = "title_artist"
            raw = f"{title} — {artist}"
        else:
            basis = "filename"
            raw = re.sub(
                r"(?:[_\s-]+)(?:HD|S|D)\d+(?:[_\s-].*)?$",
                "",
                Path(chart.source_path).stem,
                flags=re.IGNORECASE,
            )
    value = _normalize_group_value(raw)
    if not value:
        raise _chart_error(chart.source_path, f"empty normalized song identity from {basis}")
    group_id = hashlib.sha256(f"{basis}\0{value}".encode("utf-8")).hexdigest()
    return group_id, basis, raw, value


def _level_band(level: int) -> str:
    if level < 10:
        return "01-09"
    if level < 15:
        return "10-14"
    if level < 20:
        return "15-19"
    if level < 25:
        return "20-24"
    return "25+"


def _safe_stem(stem: str) -> str:
    value = _normalize_group_value(stem).replace("-", "_")
    return (value or "chart")[:80]


def _label_disagreements(candidate: pd.DataFrame, selected: pd.DataFrame) -> int:
    count = 0
    for candidate_label, selected_label in zip(
        candidate["Limb annotation"], selected["Limb annotation"], strict=True
    ):
        width = max(len(candidate_label), len(selected_label))
        count += sum(
            (candidate_label[index] if index < len(candidate_label) else None)
            != (selected_label[index] if index < len(selected_label) else None)
            for index in range(width)
        )
    return count


def _write_csv(path: Path, rows: list[dict], columns: tuple[str, ...], sort_by) -> None:
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        frame = frame.sort_values(list(sort_by), kind="stable").reset_index(drop=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _authoritative_files(dataset_root: Path) -> list[Path]:
    files = []
    for path in dataset_root.rglob("*"):
        if not path.is_file() or path.name == "checksums.sha256":
            continue
        relative = path.relative_to(dataset_root)
        if relative.parts and relative.parts[0] == "cache":
            continue
        files.append(path)
    return sorted(files, key=lambda path: path.relative_to(dataset_root).as_posix())


def _checksum_lines(dataset_root: Path) -> list[str]:
    return [
        f"{_sha256_file(path)}  {path.relative_to(dataset_root).as_posix()}"
        for path in _authoritative_files(dataset_root)
    ]


def dataset_checksum(dataset_root) -> str:
    """Verify authoritative files and hash their sorted checksum manifest.

    The stable dataset checksum is SHA-256 of the exact UTF-8 bytes of
    ``checksums.sha256``. That file contains sorted ``sha256  relative/path``
    lines for dataset.json, manifest.csv, every audit, and every canonical
    chart. It excludes itself and the rebuildable cache directory.
    """
    root = Path(dataset_root)
    checksum_path = root / "checksums.sha256"
    if not checksum_path.is_file():
        raise FileNotFoundError(f"dataset checksum manifest is missing: {checksum_path}")
    stored = checksum_path.read_bytes()
    expected = "\n".join(_checksum_lines(root)).encode("utf-8") + b"\n"
    if stored != expected:
        raise ValueError(f"dataset checksum mismatch: {checksum_path}")
    return hashlib.sha256(stored).hexdigest()


def load_manifest(dataset_root) -> pd.DataFrame:
    """Load a canonical manifest and enforce its immutable split invariants."""
    root = Path(dataset_root)
    path = root / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"dataset manifest is missing: {path}")
    manifest = pd.read_csv(path, keep_default_na=False)
    missing = [column for column in MANIFEST_COLUMNS if column not in manifest.columns]
    if missing:
        raise ValueError(f"manifest missing required columns: {', '.join(missing)}")
    leakage = manifest.groupby("song_group_id")["split"].nunique()
    if not leakage.empty and leakage.max() > 1:
        groups = ", ".join(sorted(leakage[leakage > 1].index.astype(str)))
        raise ValueError(f"song groups occur in multiple splits: {groups}")
    if not manifest["input_hash"].is_unique:
        raise ValueError("manifest contains duplicate input hashes")
    if not manifest["chart_id"].is_unique:
        raise ValueError("manifest contains duplicate chart IDs")
    invalid_splits = sorted(set(manifest["split"]) - {"train", "val", "test"})
    if invalid_splits:
        raise ValueError(f"manifest contains invalid splits: {invalid_splits}")
    for canonical_path in manifest["canonical_path"]:
        relative = Path(canonical_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"manifest contains unsafe canonical path: {canonical_path}")
        if not (root / relative).is_file():
            raise FileNotFoundError(f"canonical chart is missing: {root / relative}")
    return manifest


def _git_revision() -> str:
    repository = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _combined_hash(paths: list[Path], root: Path) -> str:
    lines = [f"{_sha256_file(path)}  {path.relative_to(root).as_posix()}" for path in paths]
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def _distribution(manifest: pd.DataFrame) -> dict:
    output = {}
    for split in ("train", "val", "test"):
        split_rows = manifest.loc[manifest["split"] == split]
        output[split] = {
            "arrows": int(split_rows["arrow_count"].sum()),
            "charts": int(len(split_rows)),
            "song_groups": int(split_rows["song_group_id"].nunique()),
            "modes": {
                mode: {
                    "arrows": int(rows["arrow_count"].sum()),
                    "charts": int(len(rows)),
                }
                for mode, rows in split_rows.groupby("mode", sort=True)
            },
            "level_bands": {
                band: {
                    "arrows": int(rows["arrow_count"].sum()),
                    "charts": int(len(rows)),
                }
                for band, rows in split_rows.groupby("level_band", sort=True)
            },
        }
    return output


def _build_canonical_dataset(config: DatasetBuildConfig) -> dict:
    if not isinstance(config, DatasetBuildConfig):
        raise TypeError("config must be a DatasetBuildConfig")
    source_root = config.source_root.resolve()
    # Keep the final path lexical so Task 2 can still reject an output symlink.
    output_root = config.output_root.absolute()
    if not source_root.is_dir():
        raise FileNotFoundError(f"source root is not a directory: {source_root}")
    if output_root.exists() and not config.rebuild:
        raise FileExistsError(f"output already exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staged_root = output_root.with_name(f"{output_root.name}.staging")
    backup_root = output_root.with_name(f".{output_root.name}.backup")
    if backup_root.exists() or backup_root.is_symlink():
        raise FileExistsError(f"backup already exists: {backup_root}")

    paths = _discover_sources(source_root, output_root)
    if not paths:
        raise ValueError(f"no source CSV files found below {source_root}")
    sources = [_validate_chart(path, source_root) for path in paths]
    source_by_path = {source.path: source for source in sources}
    groups: dict[str, list[_SourceChart]] = {}
    for source in sources:
        groups.setdefault(source.input_hash, []).append(source)

    selected = []
    duplicate_rows = []
    conflict_rows = []
    for input_hash in sorted(groups):
        candidates = groups[input_hash]
        try:
            selected_path = choose_canonical([candidate.path for candidate in candidates])
        except Exception as error:
            candidate_names = ", ".join(candidate.source_path for candidate in candidates)
            raise ValueError(
                f"could not determine source revision for chart candidates {candidate_names}: {error}"
            ) from error
        canonical = source_by_path[selected_path]
        selected.append(canonical)
        chart_id = input_hash

        annotation_groups: dict[str, list[_SourceChart]] = {}
        for candidate in candidates:
            annotation_groups.setdefault(candidate.annotation_hash, []).append(candidate)
        for digest in sorted(annotation_groups):
            exact = annotation_groups[digest]
            if len(exact) < 2:
                continue
            representative_path = choose_canonical([candidate.path for candidate in exact])
            representative = source_by_path[representative_path]
            for duplicate in exact:
                if duplicate.path == representative.path:
                    continue
                duplicate_rows.append(
                    {
                        "chart_id": chart_id,
                        "input_hash": input_hash,
                        "annotation_hash": digest,
                        "source_path": duplicate.source_path,
                        "representative_source_path": representative.source_path,
                    }
                )
        if len(annotation_groups) > 1:
            for candidate in candidates:
                conflict_rows.append(
                    {
                        "chart_id": chart_id,
                        "input_hash": input_hash,
                        "source_path": candidate.source_path,
                        "annotation_hash": candidate.annotation_hash,
                        "selected": candidate.path == canonical.path,
                        "label_disagreement_count": _label_disagreements(
                            candidate.frame, canonical.frame
                        ),
                    }
                )

    group_details = {chart.input_hash: _song_group(chart) for chart in selected}
    split_by_group = assign_group_splits(
        [details[0] for details in group_details.values()], config.seed, config.ratios
    )

    (staged_root / "audits").mkdir()
    for split in ("train", "val", "test"):
        for mode in ("singles", "doubles"):
            (staged_root / "charts" / split / mode).mkdir(parents=True)
    (staged_root / "cache" / "lgbm").mkdir(parents=True)
    (staged_root / "cache" / "transformer").mkdir(parents=True)

    manifest_rows = []
    masked_rows = []
    canonical_paths = []
    for chart in sorted(selected, key=lambda item: item.input_hash):
        group_id, group_basis, group_raw, group_value = group_details[chart.input_hash]
        split = split_by_group[group_id]
        chart_id = chart.input_hash
        filename = f"{chart_id}_{_safe_stem(chart.path.stem)}.csv"
        canonical_relative = Path("charts") / split / chart.mode / filename
        canonical_path = staged_root / canonical_relative
        masked, mask_audit = mask_special_labels(chart.frame)
        masked.to_csv(canonical_path, index=False, lineterminator="\n")
        canonical_paths.append(canonical_path)
        for item in mask_audit:
            active_line = chart.frame.iloc[item.row_idx]["Line with active holds"][1:]
            active_positions = [
                arrow_pos
                for arrow_pos, action in enumerate(active_line)
                if action != "0"
            ]
            arrow_pos = active_positions[item.limb_idx]
            masked_rows.append(
                {
                    "chart_id": chart_id,
                    "source_path": chart.source_path,
                    "row_idx": item.row_idx,
                    "limb_idx": item.limb_idx,
                    "arrow_pos": arrow_pos,
                    "original_symbol": item.symbol,
                    "is_downpress": active_line[arrow_pos] in "12",
                    "split": split,
                }
            )
        manifest_rows.append(
            {
                "chart_id": chart_id,
                "input_hash": chart.input_hash,
                "annotation_hash": chart.annotation_hash,
                "source_path": chart.source_path,
                "canonical_path": canonical_relative.as_posix(),
                "song_group_id": group_id,
                "song_group_basis": group_basis,
                "song_group_raw": group_raw,
                "song_group_value": group_value,
                "split": split,
                "mode": chart.mode,
                "level": chart.level,
                "level_band": _level_band(chart.level),
                "row_count": len(chart.frame),
                "arrow_count": chart.arrow_count,
                "annotation_count": sum(
                    len(value) for value in chart.frame["Limb annotation"]
                ),
                "masked_label_count": len(mask_audit),
            }
        )

    manifest_path = staged_root / "manifest.csv"
    _write_csv(manifest_path, manifest_rows, MANIFEST_COLUMNS, ("chart_id",))
    duplicate_path = staged_root / "audits/duplicate-sources.csv"
    conflict_path = staged_root / "audits/annotation-conflicts.csv"
    masked_path = staged_root / "audits/masked-labels.csv"
    _write_csv(
        duplicate_path,
        duplicate_rows,
        DUPLICATE_COLUMNS,
        ("input_hash", "annotation_hash", "source_path"),
    )
    _write_csv(
        conflict_path,
        conflict_rows,
        CONFLICT_COLUMNS,
        ("input_hash", "source_path"),
    )
    _write_csv(
        masked_path,
        masked_rows,
        MASKED_COLUMNS,
        ("chart_id", "row_idx", "limb_idx"),
    )
    manifest = pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS)
    source_snapshot_lines = [
        f"{source.source_path}\0{source.input_hash}\0{source.annotation_hash}"
        for source in sources
    ]
    metadata = {
        "schema_version": SCHEMA_VERSION,
        # Physical checkout paths stay runtime-only; manifest paths are relative
        # to this logical source namespace.
        "source_root_name": config.source_root.name or ".",
        "seed": config.seed,
        "split_ratios": {
            "train": config.ratios[0],
            "val": config.ratios[1],
            "test": config.ratios[2],
        },
        "code_revision": _git_revision(),
        "counts": {
            "source_charts": len(sources),
            "canonical_charts": len(selected),
            "duplicate_sources": len(duplicate_rows),
            "conflict_candidates": len(conflict_rows),
            "masked_labels": len(masked_rows),
            "masked_downpress_targets": sum(
                row["is_downpress"] for row in masked_rows
            ),
        },
        "distribution": _distribution(manifest),
        "hashes": {
            "source_snapshot_sha256": hashlib.sha256(
                ("\n".join(source_snapshot_lines) + "\n").encode("utf-8")
            ).hexdigest(),
            "manifest_sha256": _sha256_file(manifest_path),
            "canonical_charts_sha256": _combined_hash(canonical_paths, staged_root),
            "audits_sha256": _combined_hash(
                [conflict_path, duplicate_path, masked_path], staged_root
            ),
        },
    }
    dataset_path = staged_root / "dataset.json"
    dataset_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    checksum_path = staged_root / "checksums.sha256"
    checksum_path.write_text(
        "\n".join(_checksum_lines(staged_root)) + "\n", encoding="utf-8"
    )
    checksum = dataset_checksum(staged_root)
    atomic_replace_directory(staged_root, output_root, config.rebuild)
    result = dict(metadata)
    result["dataset_checksum"] = checksum
    return result


@contextmanager
def _dataset_build_lock(output_root: Path):
    lock_path = output_root.with_name(f".{output_root.name}.lock")
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o644)
    except OSError as error:
        raise RuntimeError(f"could not open dataset build lock: {lock_path}") from error
    with os.fdopen(descriptor, "r+b") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RuntimeError(
                    f"dataset build already in progress for output: {output_root}"
                ) from error
            raise
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def build_canonical_dataset(config: DatasetBuildConfig) -> dict:
    """Validate sources and atomically install a deterministic dataset snapshot."""
    if not isinstance(config, DatasetBuildConfig):
        raise TypeError("config must be a DatasetBuildConfig")
    output_root = config.output_root.absolute()
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with _dataset_build_lock(output_root):
        staged_root = output_root.with_name(f"{output_root.name}.staging")
        if staged_root.exists() or staged_root.is_symlink():
            raise FileExistsError(f"staging output already exists: {staged_root}")
        staged_root.mkdir()
        try:
            return _build_canonical_dataset(config)
        except BaseException as error:
            if staged_root.is_symlink() or (
                staged_root.exists() and not staged_root.is_dir()
            ):
                raise RuntimeError(
                    f"owned staging path changed type during failed build: {staged_root}"
                ) from error
            if staged_root.exists():
                shutil.rmtree(staged_root)
            raise


__all__ = [
    "DatasetBuildConfig",
    "assign_group_splits",
    "build_canonical_dataset",
    "dataset_checksum",
    "load_manifest",
]
