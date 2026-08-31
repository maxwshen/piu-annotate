# Limb-use Transformer v1 Design

Date: 2026-08-31

## Objective

Build a reproducible, leakage-resistant limb-use benchmark and compare the existing LightGBM model family with a small PyTorch bidirectional encoder-only transformer. The primary task is teacher-forced masked-target prediction: for each target arrow, the model may use every other available ground-truth limb label but must not observe the target's own label. Secondary evaluations measure cold-start and current-style iterative inference.

Work remains on the `transformer` branch. The branch is kept as-is throughout development rather than merged or pushed automatically.

## Scope

The work includes:

- installing and pinning CUDA-enabled PyTorch in the `piu-annotate` Conda environment;
- producing a versioned canonical dataset snapshot from `artifacts/manual-chartstructs/`;
- resolving duplicate and conflicting annotations deterministically;
- masking `e`, `h`, and unknown labels from targets and ground-truth context;
- assigning immutable 70/15/15 song-grouped train/validation/test splits;
- retraining the existing four-model LightGBM suite separately for singles and doubles without changing its model definitions or hyperparameters;
- implementing and training separate small singles and doubles transformers;
- evaluating both model families through a shared metric implementation;
- adapting the transformer to the existing pattern-reasoning and tactical inference pipeline for secondary evaluation; and
- writing `markdown/260831-transformer-v1-eval.md`.

The work does not include a causal decoder, unified singles/doubles transformer, label corruption, scheduled sampling, efficient-attention variant, or production replacement of the current `120524` model suite.

## Environment

`environment.yml` will include a CUDA-enabled PyTorch release compatible with the installed NVIDIA 535.288.01 driver and CUDA 12.2 driver capability. The initial target is PyTorch 2.5.1 with CUDA 12.1 runtime support. The environment will also include `pytest` for the new automated test suite.

Installation is accepted only after all of the following succeed inside `piu-annotate`:

- `torch.cuda.is_available()` is true;
- an A100 device is visible;
- a BF16 matrix operation executes on CUDA; and
- existing chart featurization and LightGBM model loading continue to work.

## Canonical Dataset v1

### Layout

The deterministic dataset builder writes:

```text
artifacts/limbuse-dataset-v1/
├── dataset.json
├── manifest.csv
├── checksums.sha256
├── audits/
│   ├── duplicate-sources.csv
│   ├── annotation-conflicts.csv
│   └── masked-labels.csv
├── charts/
│   ├── train/{singles,doubles}/
│   ├── val/{singles,doubles}/
│   └── test/{singles,doubles}/
└── cache/
    ├── lgbm/
    └── transformer/
```

Canonical CSV files and manifests are the source of truth. LightGBM arrays and transformer tensors are derived caches and can be deleted and rebuilt.

### Source discovery

The builder recursively discovers CSVs under `artifacts/manual-chartstructs/` and ignores any path containing the component `exclude`. It validates required columns, note-line widths, annotations, metadata parsing, chart mode, chart level, and nonempty prediction coordinates. Every error names the source file.

### Chart identity and deduplication

An input identity SHA-256 is computed from normalized `Time`, `Beat`, `Line`, and `Line with active holds` values. Annotation identity additionally includes `Limb annotation`.

All source copies with the same input identity represent one chart. Exact duplicates are audited and collapsed. When input-identical copies disagree in annotation:

1. choose the source with the newest dated parent directory;
2. interpret `piucenter-manual-090624` as 2024-09-06;
3. use the lexical source path as a deterministic tie-breaker; and
4. record every candidate source, its annotation hash, selection status, and label-disagreement counts in `annotation-conflicts.csv`.

The canonical chart ID is derived from the input identity hash. Canonical filenames combine this ID with a sanitized human-readable source stem, preventing filename collisions.

### Label masking

Every `e` or `h` annotation character is replaced by `?` in the canonical CSV. Existing `?` remains `?`. Masked positions:

- are excluded from target loss and all metrics;
- use an unknown label-context ID rather than left or right; and
- remain present as chart tokens so timing and structural context are not removed.

`masked-labels.csv` records chart ID, source, row, limb position, original symbol, and split.

### Song grouping

The song group ID is derived in this order:

1. normalized basename of metadata `ssc_file`;
2. normalized metadata title and artist when present; or
3. normalized chart filename after removing mode, level, and style suffixes.

The manifest records the selected grouping method and raw grouping value. A validation pass asserts that no song group occurs in more than one split.

### Split assignment

Song groups are deterministically shuffled with seed `260831` and assigned 70% train, 15% validation, and 15% test. Assignment targets group counts and records the resulting chart, arrow, mode, and level-band distributions. The first written manifest is immutable: the builder refuses to overwrite `artifacts/limbuse-dataset-v1/` unless `--rebuild` is explicit.

Rebuilding from unchanged inputs must reproduce byte-identical `dataset.json`, `manifest.csv`, audit tables, canonical CSV contents, and checksums. `dataset.json` records the schema version, source root, seed, split ratios, code revision, source/canonical counts, masking counts, and hashes.

## Clean LightGBM Baseline

The clean baseline preserves:

- four binary classifiers per mode: `arrows_to_limb`, `arrowlimbs_to_limb`, `arrows_to_matchnext`, and `arrows_to_matchprev`;
- the current primitive features and symmetric 20-arrow context;
- the current additional 40 neighbor-limb and 17 previous-same-panel-limb features;
- categorical feature declarations;
- binary objectives and metrics;
- LightGBM's default 100 boosting rounds; and
- current candidate scoring and tactical logic.

Only orchestration changes. Training examples come exclusively from canonical training charts. The validation and test sets are never randomly mixed into training. Masked targets are filtered out; masked context is encoded as unknown (`-1`). No early stopping or validation-based hyperparameter changes are introduced.

The eight models, portable config, feature names, package versions, dataset checksum, and training logs are written to:

```text
artifacts/models/limbuse-clean-v1/
```

## Transformer v1

### Mode separation

Singles and doubles use separate models with the same architecture and optimization settings. Singles retain a five-panel line representation; doubles retain ten panels.

### Token sequence

One token represents each prediction coordinate: a tap (`1`) or hold start (`2`). Multiple downpresses on the same chart row become consecutive tokens and share row-level features.

Each token representation combines:

- learned panel-position and action embeddings;
- learned per-panel active-line state embeddings for empty, tap, hold start, hold release, and active hold;
- chart level;
- downpress count, within-row arrow index, and multihit/shared-row features;
- bracketability and previous/next repeated-line flags;
- active-hold and adjacent-release flags;
- standardized `log1p` timing features for prior downpress, same-panel use, beat delta, and time delta; and
- sinusoidal absolute token position.

Continuous normalization statistics are calculated from training charts only, stored with the checkpoint, and reused unchanged for validation and test.

### Chart encoder

The chart-only backbone uses:

- four pre-norm `torch.nn.TransformerEncoderLayer` blocks;
- hidden size 128;
- four attention heads;
- feed-forward size 512;
- dropout 0.1; and
- padding masks for length-bucketed variable-length batches.

The complete chart is non-causally visible. Full attention is used in v1.

### Leak-free teacher-forced context

Ground-truth limb context must not expose a target's own label directly or indirectly.

The chart encoder first produces label-free hidden states `H`. Label-context key/value states are constructed once from `H` plus left/right/unknown context embeddings. A single multi-head cross-attention layer uses label-free `H` as queries and the static context states as keys/values. A diagonal attention mask prevents query position `i` from attending key/value position `i`.

There is no label-conditioned self-attention stack after this operation. Therefore label `y_i` cannot travel from token `i` through another label-conditioned token and return to target `i`. All non-target ground-truth labels remain available in the same parallel forward pass.

### Heads and objectives

The model exposes:

1. a teacher-forced left/right head from the fused cross-attention state;
2. a direct chart-only left/right head from `H`; and
3. a same/alternate transition head from adjacent chart-only hidden states.

The training objective is:

```text
teacher_forced_cross_entropy
+ 0.5 * direct_cross_entropy
+ 0.25 * transition_cross_entropy
```

Masked labels do not contribute to limb loss. A transition contributes only if both labels are available. V1 does not corrupt, replace, or schedule ground-truth label context.

### Optimization

Training uses AdamW, BF16 automatic mixed precision, gradient clipping, learning-rate warmup followed by cosine decay, length-bucketed batches, and validation-based early stopping. The exact learning rate, weight decay, batch token budget, warmup fraction, patience, and epoch ceiling are stored in configuration and selected before test evaluation.

Three deterministic seeds per mode are run if total runtime is reasonable. Singles and doubles may train concurrently on separate A100s. Validation selects the epoch within each seed. No transformer architecture or hyperparameter is selected using the test split.

### Artifacts

```text
artifacts/transformers/260831-v1/
├── singles/{seed}/
│   ├── config.yaml
│   ├── best.pt
│   ├── last.pt
│   └── history.csv
├── doubles/{seed}/
│   ├── config.yaml
│   ├── best.pt
│   ├── last.pt
│   └── history.csv
└── evaluation/
```

Every checkpoint contains model state, optimizer-independent inference config, normalization statistics, mode, seed, dataset checksum, and package versions. Loading rejects mode, schema, or dataset-checksum mismatches unless an explicit diagnostic override is supplied.

## Evaluation

### Shared evaluator

LightGBM and transformer predictions are converted to a common per-arrow record schema. Aggregate metrics are calculated by the same functions. Per-chart prediction records and aggregate JSON/CSV tables are persisted under the run's evaluation directory.

### Primary: teacher-forced masked-target evaluation

For each validation or test chart, every available target is predicted while its own label is hidden and all other available ground-truth labels are context. LightGBM uses its existing center-excluding neighbor-label features. The transformer uses diagonal-masked static label cross-attention.

This comparison evaluates `arrowlimbs_to_limb` against the transformer's teacher-forced head and is the primary result.

### Secondary: cold-start evaluation

LightGBM uses `arrows_to_limb`. The transformer uses its direct chart-only head. Both predict all targets in parallel without ground-truth limb context.

### Secondary: realistic iterative evaluation

The clean LightGBM suite runs through the existing `PatternReasoner`, `Tactician`, candidate search, and hard corrections.

A transformer adapter implements the interfaces expected by `Tactician`:

- direct head for initial predictions;
- teacher-forced head supplied with candidate predicted labels rather than ground truth;
- transition head aligned as next/previous match probabilities; and
- standard probability/log-probability methods.

The existing reasoner, search, and physical corrections remain unchanged. This evaluation intentionally measures the distribution shift from gold context at training to candidate context at realistic inference.

### Metrics and slices

All applicable evaluations report:

- arrow micro accuracy;
- binary negative log likelihood;
- Brier score;
- expected calibration error with fixed bins;
- chart-macro accuracy mean, median, standard deviation, and quantiles;
- same/alternate transition accuracy, precision, recall, and F1;
- results by mode, level band, chart-length band, tap/hold start, single/multihit row, active hold, and bracketable line;
- per-chart runtime and arrows per second; and
- peak allocated GPU memory for transformer runs.

Realistic evaluation additionally reports raw versus post-tactics accuracy and counts of impossible multihits, impossible active-hold combinations, and reasoned run-pattern violations.

The test split is evaluated after the architecture, training configuration, checkpoint-selection rule, and reporting code are frozen using validation results.

## Code Structure

Package code:

```text
piu_annotate/transformer/
├── __init__.py
├── dataset.py
├── model.py
├── training.py
├── adapter.py
├── evaluation.py
└── artifacts.py
```

Command-line entry points:

```text
cli/limbuse/build_dataset.py
cli/limbuse/train_clean_lgbm.py
cli/limbuse/train_transformer.py
cli/limbuse/eval_transformer.py
```

Existing limb-use code is reused rather than copied when behavior must remain identical. New shared evaluation logic may be called by both the clean LightGBM and transformer CLIs.

## Testing

CPU tests cover:

- stable chart/input identities;
- exact-duplicate collapse;
- newest-annotation-wins conflict selection;
- deterministic split reproduction;
- no song-group leakage;
- `e/h/?` target and context masking;
- manifest and checksum stability;
- token values, shapes, padding, and continuous normalization;
- teacher-context diagonal masking;
- a leakage regression proving that changing a target's supplied context label cannot change that target output while changing a neighboring label can;
- masked loss and transition loss;
- checkpoint round-trip equality;
- LightGBM/transformer evaluation-schema parity; and
- transformer adapter compatibility with `Tactician`.

CUDA integration tests cover BF16 execution, a training step, checkpoint reload, and prediction on a real chart. End-to-end acceptance additionally builds the full dataset, trains both model families, evaluates all three modes, and regenerates the final report tables from persisted machine-readable results.

## Reproducibility and Failure Handling

Commands persist their resolved configuration, random seed, git revision, package versions, source/split/checkpoint hashes, and wall-clock timing.

The system fails with source-identifying messages for malformed charts, empty prediction sequences, unsupported symbols, nonfinite features/losses, missing artifacts, checksum mismatches, cross-mode checkpoint use, or incomplete prediction records. Dataset creation refuses unintended overwrite. Trainers never fall back to a different split or silently include masked labels.

## Report

`markdown/260831-transformer-v1-eval.md` will include:

- canonical dataset composition, deduplication, conflicts, masking, and split balance;
- exact model and optimization configurations;
- training curves and seed variability;
- primary teacher-forced LightGBM-versus-transformer comparisons;
- cold-start and realistic-pipeline comparisons;
- metric slices, calibration, physical violations, runtime, and GPU memory;
- limitations, especially teacher-forcing distribution shift and the small number of independent song groups; and
- an evidence-based recommendation for transformer v2.
