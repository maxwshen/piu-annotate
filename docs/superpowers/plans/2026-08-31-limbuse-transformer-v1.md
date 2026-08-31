# Limb-use Transformer v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Build a deterministic song-grouped limb-use dataset, retrain a leakage-free LightGBM baseline, train separate teacher-forced singles and doubles transformer taggers on local A100s, evaluate both through shared metrics and realistic inference, and publish the v1 evaluation report.

**Architecture:** Canonical CSV snapshots and an immutable manifest are the source of truth; LightGBM arrays and PyTorch tensors are derived from those files. A chart-only bidirectional transformer feeds direct and transition heads, while a single diagonal-masked cross-attention layer consumes static ground-truth limb context for leak-free teacher-forced prediction. Shared per-arrow records drive all aggregate metrics, and a TransformerTactician adapter reuses the current structured inference pipeline.

**Tech Stack:** Python 3.12, pandas, NumPy, scikit-learn, LightGBM, PyTorch 2.5.1+cu121, CUDA/BF16 on NVIDIA A100, pytest, YAML/JSON/CSV artifacts.

**Spec:** docs/superpowers/specs/2026-08-31-limbuse-transformer-v1-design.md

## Global Constraints

- Remain on branch transformer; do not merge or push automatically.
- Canonical dataset path: artifacts/limbuse-dataset-v1/. Split seed: 260831. Ratios: 70/15/15 by song group.
- Resolve input-identical conflicts by newest dated parent; piucenter-manual-090624 means 2024-09-06; lexical path breaks ties.
- Replace e and h with ?. Unknown labels never contribute to targets/metrics and use unknown context.
- Train separate singles and doubles models.
- Keep the current LightGBM tasks, features, categorical declarations, binary objectives, and default 100 boosting rounds.
- Transformer v1: four pre-norm layers, d_model 128, four heads, FFN 512, dropout 0.1, full bidirectional attention.
- Teacher context is ground truth only in v1; there is no corruption or scheduled sampling.
- Static diagonal-masked label cross-attention must prevent y_i from influencing prediction i.
- Test evaluation begins only after configuration, checkpoint selection, and reporting code are frozen on validation.
- Final report: markdown/260831-transformer-v1-eval.md.

## File Map

- environment.yml, README.md, pytest.ini: reproducible CUDA/PyTorch setup.
- piu_annotate/transformer/artifacts.py: hashing, precedence, atomic artifact writes.
- piu_annotate/transformer/dataset.py: canonical builder, manifest, sequence tensors, normalization, collation.
- piu_annotate/transformer/baseline.py: clean-split LightGBM training.
- piu_annotate/transformer/model.py: token encoder, transformer, leak-free context, heads.
- piu_annotate/transformer/training.py: losses, optimization, checkpoints.
- piu_annotate/transformer/evaluation.py: common records, metrics, slices, writers.
- piu_annotate/transformer/adapter.py: TransformerTactician and realistic inference.
- cli/limbuse/build_dataset.py, train_clean_lgbm.py, train_transformer.py, eval_transformer.py: CLIs.
- tests/transformer/: unit and CUDA tests.
- markdown/260831-transformer-v1-eval.md: final report.

---

### Task 1: Pin and verify CUDA PyTorch

**Files:**
- Modify: environment.yml
- Modify: README.md
- Create: pytest.ini
- Create: tests/transformer/test_cuda_environment.py
- Preserve/commit: markdown/260831-limbuse-transformer-survey.md

**Interfaces:**
- Consumes: Conda environment piu-annotate and NVIDIA A100.
- Produces: torch 2.5.1+cu121, pytest marker cuda, verified BF16 CUDA execution.

- [ ] **Step 1: Commit the already completed survey separately**

~~~bash
git add markdown/260831-limbuse-transformer-survey.md
git commit -m "docs: survey limb-use transformer upgrade"
~~~

- [ ] **Step 2: Write the failing CUDA test**

~~~python
# tests/transformer/test_cuda_environment.py
import pytest

@pytest.mark.cuda
def test_a100_executes_bfloat16_matmul():
    import torch
    assert torch.__version__.startswith("2.5.1")
    assert torch.cuda.is_available()
    assert "A100" in torch.cuda.get_device_name(0)
    x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
    y = x @ x
    assert y.dtype == torch.bfloat16
    assert torch.all(y == 64)
~~~

~~~ini
# pytest.ini
[pytest]
markers =
    cuda: requires a CUDA GPU
~~~

- [ ] **Step 3: Verify RED**

Run: conda run -n piu-annotate pytest tests/transformer/test_cuda_environment.py -v

Expected: collection fails with ModuleNotFoundError for torch.

- [ ] **Step 4: Add dependencies and documentation**

The environment tail must be:

~~~yaml
  - hackerargs=1.1.1
  - pytest
  - pip
  - pip:
      - --extra-index-url https://download.pytorch.org/whl/cu121
      - torch==2.5.1+cu121
      - -e .
~~~

README verification command:

~~~bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
~~~

- [ ] **Step 5: Update and verify GREEN**

~~~bash
mamba env update -n piu-annotate -f environment.yml --prune
conda run -n piu-annotate pytest tests/transformer/test_cuda_environment.py -v
PYTHONDONTWRITEBYTECODE=1 conda run -n piu-annotate python -c "import lightgbm, pandas, piu_annotate, torch; assert torch.cuda.is_available()"
~~~

Expected: PASS and exit 0.

- [ ] **Step 6: Commit**

~~~bash
git add environment.yml README.md pytest.ini tests/transformer/test_cuda_environment.py
git commit -m "build: add CUDA PyTorch environment"
~~~

---

### Task 2: Implement deterministic artifact primitives

**Files:**
- Create: piu_annotate/transformer/__init__.py
- Create: piu_annotate/transformer/artifacts.py
- Create: tests/transformer/conftest.py
- Create: tests/transformer/test_artifacts.py

**Interfaces:**
- Produces MaskedLabel(row_idx, limb_idx, symbol).
- Produces chart_input_hash(df), annotation_hash(df), source_revision_date(path), choose_canonical(paths), mask_special_labels(df), atomic_replace_directory(staged, output, rebuild).

- [ ] **Step 1: Add a synthetic chart fixture**

~~~python
# tests/transformer/conftest.py
@pytest.fixture
def write_chart(tmp_path):
    def _write(relative, labels=("l", "r"), title="Song"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "Time": [1.0, 2.0], "Beat": [1.0, 2.0],
            "Line": ["\x60" + "10000", "\x60" + "00001"],
            "Line with active holds": ["\x60" + "10000", "\x60" + "00001"],
            "Comment": ["", ""], "Limb annotation": list(labels),
            "Metadata": [json.dumps({"TITLE": title, "ARTIST": "Artist", "METER": "10"}), ""],
        }).to_csv(path, index=False)
        return path
    return _write
~~~

- [ ] **Step 2: Write failing behavior tests**

~~~python
def test_input_hash_ignores_annotations(write_chart):
    a = pd.read_csv(write_chart("092124/chart.csv", ("l", "r")), keep_default_na=False)
    b = pd.read_csv(write_chart("101824/chart.csv", ("r", "l")), keep_default_na=False)
    assert chart_input_hash(a) == chart_input_hash(b)

def test_choose_canonical_uses_newest_revision(write_chart):
    old = write_chart("piucenter-manual-090624/chart.csv")
    new = write_chart("101824/chart.csv")
    assert choose_canonical([new, old]) == new

def test_mask_special_labels_preserves_positions():
    masked, audit = mask_special_labels(pd.DataFrame({"Limb annotation": ["lerh?"]}))
    assert masked["Limb annotation"].tolist() == ["l?r??"]
    assert [(x.limb_idx, x.symbol) for x in audit] == [(1, "e"), (3, "h")]
~~~

- [ ] **Step 3: Verify RED**

Run: conda run -n piu-annotate pytest tests/transformer/test_artifacts.py -v

Expected: missing piu_annotate.transformer import.

- [ ] **Step 4: Implement the public API**

~~~python
IDENTITY_COLUMNS = ("Time", "Beat", "Line", "Line with active holds")

@dataclass(frozen=True)
class MaskedLabel:
    row_idx: int
    limb_idx: int
    symbol: str

def chart_input_hash(df):
    payload = df.loc[:, IDENTITY_COLUMNS].to_csv(index=False, lineterminator="\n").encode()
    return hashlib.sha256(payload).hexdigest()

def annotation_hash(df):
    columns = (*IDENTITY_COLUMNS, "Limb annotation")
    return hashlib.sha256(df.loc[:, columns].to_csv(index=False, lineterminator="\n").encode()).hexdigest()

def source_revision_date(path):
    if path.parent.name == "piucenter-manual-090624":
        return date(2024, 9, 6)
    return datetime.strptime(path.parent.name, "%m%d%y").date()

def choose_canonical(paths):
    return max(paths, key=lambda path: (source_revision_date(path), str(path)))
~~~

mask_special_labels replaces only e/h; atomic_replace_directory refuses an existing output without rebuild, renames an existing output to a sibling backup during explicit rebuild, installs the staged directory, then removes only that exact backup.

- [ ] **Step 5: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_artifacts.py -v
git add piu_annotate/transformer tests/transformer
git commit -m "feat: add deterministic limb-use artifact primitives"
~~~

---

### Task 3: Build the canonical snapshot and song-group splits

**Files:**
- Create: piu_annotate/transformer/dataset.py
- Create: cli/limbuse/build_dataset.py
- Create: tests/transformer/test_dataset_builder.py

**Interfaces:**
- DatasetBuildConfig(source_root, output_root, seed=260831, ratios=(0.70, 0.15, 0.15), rebuild=False).
- build_canonical_dataset(config) -> dict.
- load_manifest(dataset_root) -> DataFrame.
- dataset_checksum(dataset_root) -> str.

- [ ] **Step 1: Write failing snapshot tests**

~~~python
def test_builder_deduplicates_masks_and_prevents_song_leakage(write_chart, tmp_path):
    write_chart("092124/song_a_S10_ARCADE.csv", ("l", "r"), "A")
    write_chart("101824/song_a_S10_ARCADE.csv", ("e", "r"), "A")
    write_chart("101824/song_a_D10_ARCADE.csv", ("l", "r"), "A")
    for idx in range(12):
        write_chart(f"101824/song_{idx}_S10_ARCADE.csv", title=f"Song {idx}")
    out = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(tmp_path, out))
    manifest = load_manifest(out)
    assert manifest["input_hash"].is_unique
    assert manifest.groupby("song_group_id")["split"].nunique().max() == 1
    row = manifest.loc[manifest.source_path.str.contains("song_a_S10")].iloc[0]
    canonical = pd.read_csv(out / row.canonical_path, keep_default_na=False)
    assert canonical["Limb annotation"].iloc[0] == "?"
    assert (out / "checksums.sha256").is_file()

def test_builder_refuses_unrequested_overwrite(write_chart, tmp_path):
    write_chart("101824/song_S10_ARCADE.csv")
    config = DatasetBuildConfig(tmp_path, tmp_path / "dataset-v1")
    build_canonical_dataset(config)
    with pytest.raises(FileExistsError):
        build_canonical_dataset(config)

def test_unchanged_inputs_reproduce_identical_files(write_chart, tmp_path):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    first = tmp_path / "outputs" / "first"; second = tmp_path / "outputs" / "second"
    build_canonical_dataset(DatasetBuildConfig(source, first))
    build_canonical_dataset(DatasetBuildConfig(source, second))
    first_files = {p.relative_to(first): p.read_bytes() for p in first.rglob("*") if p.is_file()}
    second_files = {p.relative_to(second): p.read_bytes() for p in second.rglob("*") if p.is_file()}
    assert first_files == second_files
~~~

- [ ] **Step 2: Verify RED**

Expected: DatasetBuildConfig/build_canonical_dataset imports fail.

- [ ] **Step 3: Implement deterministic group assignment**

~~~python
def assign_group_splits(group_ids, seed, ratios):
    ordered = sorted(set(group_ids))
    shuffled = [ordered[i] for i in np.random.default_rng(seed).permutation(len(ordered))]
    n_train = round(ratios[0] * len(shuffled))
    n_val = round(ratios[1] * len(shuffled))
    return {
        group_id: "train" if idx < n_train else "val" if idx < n_train + n_val else "test"
        for idx, group_id in enumerate(shuffled)
    }
~~~

Build in output_root.name + ".staging". Discover only CSV paths without an exclude path component. Group by input hash, select newest, mask labels, derive song ID from ssc basename/title+artist/stripped filename, copy sorted canonical CSVs, and write sorted manifest/audits/dataset JSON/checksums. Validate required columns, line widths, metadata, mode, level, labels, and nonempty prediction coordinates before atomic installation.

- [ ] **Step 4: Implement CLI**

~~~python
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", type=Path, default=Path("artifacts/manual-chartstructs"))
    parser.add_argument("--output_root", type=Path, default=Path("artifacts/limbuse-dataset-v1"))
    parser.add_argument("--seed", type=int, default=260831)
    parser.add_argument("--rebuild", action="store_true")
    ns = parser.parse_args()
    build_canonical_dataset(DatasetBuildConfig(ns.source_root, ns.output_root, ns.seed, rebuild=ns.rebuild))
~~~

- [ ] **Step 5: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_dataset_builder.py -v
git add piu_annotate/transformer/dataset.py cli/limbuse/build_dataset.py tests/transformer
git commit -m "feat: build canonical limb-use dataset splits"
~~~

---

### Task 4: Extract transformer sequences and batches

**Files:**
- Modify: piu_annotate/transformer/dataset.py
- Create: tests/transformer/test_sequence_dataset.py

**Interfaces:**
- ArrowSequence contains chart_id, mode, panel, action, line_state, binary, continuous, continuous_missing, within_row, row_size, level, labels, label_mask, row_indices.
- NormalizationStats(mean, std).
- chart_to_sequence(chart_id, csv_path), fit_normalization(sequences), collate_sequences(items, stats), ManifestSequenceDataset.

- [ ] **Step 1: Write failing extraction tests**

~~~python
def test_chart_to_sequence_masks_unknown(write_chart):
    seq = chart_to_sequence("chart-a", write_chart("101824/song_S10_ARCADE.csv", ("?", "r")))
    assert seq.panel.tolist() == [0, 4]
    assert seq.labels.tolist() == [-1, 1]
    assert seq.label_mask.tolist() == [False, True]
    assert seq.line_state.shape == (2, 5)
    assert seq.continuous.shape[1] == 4

def test_collate_is_finite(write_chart):
    a = chart_to_sequence("a", write_chart("101824/a_S10_ARCADE.csv"))
    b = chart_to_sequence("b", write_chart("101824/b_S10_ARCADE.csv", ("l", "?")))
    batch = collate_sequences([a, b], fit_normalization([a, b]))
    assert batch["padding_mask"].dtype == torch.bool
    assert torch.isfinite(batch["continuous"]).all()
~~~

- [ ] **Step 2: Verify RED**

Expected: sequence interfaces are absent.

- [ ] **Step 3: Implement extraction**

Use ChartStructFeaturizer.arrowdatapoints_without_3 and prediction coordinates. Continuous order: same-panel elapsed, prior-downpress elapsed, beat delta, time delta. Convert valid elapsed values with log1p; replace negative/missing with zero and mark continuous_missing. Binary order: active hold/release, prior-only-release, bracketable, repeats previous, repeats next, multihit. Encode labels as l=0, r=1, ?=-1.

- [ ] **Step 4: Implement normalization and padded collation**

Fit mean/std on training sequences only; population std zero becomes one. Pad categorical/continuous with zero, labels with -1, and padding_mask with True only after each real length. Use length-bucketed sampling with max_batch_tokens.

- [ ] **Step 5: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_sequence_dataset.py -v
git add piu_annotate/transformer/dataset.py tests/transformer/test_sequence_dataset.py
git commit -m "feat: encode limb-use transformer sequences"
~~~

---

### Task 5: Retrain the unchanged LightGBM suite on clean splits

**Files:**
- Create: piu_annotate/transformer/baseline.py
- Create: cli/limbuse/train_clean_lgbm.py
- Create: tests/transformer/test_clean_lgbm.py

**Interfaces:**
- LGBMSplit(points, labels, feature_names, chart_ids, arrow_indices).
- build_lgbm_split(dataset_root, split, mode, task).
- train_clean_suite(dataset_root, output_root, mode).

- [ ] **Step 1: Write failing masked-context tests**

~~~python
def test_arrowlimb_split_filters_unknown_target_but_keeps_unknown_context(built_dataset):
    split = build_lgbm_split(built_dataset, "train", "singles", "arrowlimbs_to_limb")
    assert set(np.unique(split.labels)) <= {0, 1}
    assert np.any(split.points[:, -57:] == -1)

def test_split_uses_only_manifest_train_charts(built_dataset):
    split = build_lgbm_split(built_dataset, "train", "singles", "arrows_to_limb")
    manifest = load_manifest(built_dataset)
    expected = set(manifest.query("split == 'train' and mode == 'singles'").chart_id)
    assert set(split.chart_ids) <= expected
~~~

- [ ] **Step 2: Verify RED**

Expected: baseline module missing.

- [ ] **Step 3: Implement task datasets**

Build all features per canonical chart, mapping ? to -1 context, then filter invalid target rows. For match tasks, exclude transitions touching unknown labels and preserve the existing forced-false chart boundary target. Keep feature order and names identical to current featurizers.

- [ ] **Step 4: Implement unchanged training**

~~~python
params = {"objective": "binary", "metric": "binary_logloss", "force_col_wise": True}
train_data = lgb.Dataset(train.points, label=train.labels, feature_name=train.feature_names,
    categorical_feature=[name for name in train.feature_names if name.startswith("cat.")])
validation_data = lgb.Dataset(validation.points, label=validation.labels,
    feature_name=validation.feature_names,
    categorical_feature=[name for name in validation.feature_names if name.startswith("cat.")])
booster = lgb.train(params, train_data, valid_sets=[validation_data])
~~~

Do not pass num_boost_round, early stopping, weights, or additional model parameters. Save eight existing-style filenames and a repo-relative model-config.yaml.

- [ ] **Step 5: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_clean_lgbm.py -v
git add piu_annotate/transformer/baseline.py cli/limbuse/train_clean_lgbm.py tests/transformer
git commit -m "feat: train clean-split LightGBM limb models"
~~~

---

### Task 6: Implement shared prediction records and metrics

**Files:**
- Create: piu_annotate/transformer/evaluation.py
- Create: tests/transformer/test_evaluation.py

**Interfaces:**
- PredictionRecord with chart/split/mode/level, arrow/row index, label, probability, prediction, action and slice flags, evaluation mode/family, runtime, post_tactics.
- records_to_frame, compute_metrics, compute_slices, write_evaluation.

- [ ] **Step 1: Write failing exact metric test**

~~~python
def test_metrics_have_known_values():
    frame = pd.DataFrame({
        "chart_id": ["a", "a", "b", "b"],
        "label": [0, 1, 0, 1],
        "prob_right": [0.1, 0.8, 0.7, 0.4],
    })
    metrics = compute_metrics(frame, n_calibration_bins=2)
    assert metrics["arrow_accuracy"] == 0.5
    assert metrics["chart_macro_accuracy"] == 0.5
    assert math.isclose(metrics["brier"], 0.225)
~~~

- [ ] **Step 2: Verify RED**

Expected: evaluation API missing.

- [ ] **Step 3: Implement metrics and slices**

Compute micro accuracy, clipped-probability NLL, Brier, fixed-bin ECE, chart macro mean/median/std/quantiles, and same/alternate precision/recall/F1 on adjacent valid arrows within each chart. Slice by mode, level band, length band, tap/hold start, multihit, active hold, bracketability, evaluation mode, and post-tactics.

- [ ] **Step 4: Implement deterministic writers**

Reject duplicate prediction keys and nonfinite probabilities. Atomically write sorted predictions.csv, metrics.json, slices.csv, metadata.json.

- [ ] **Step 5: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_evaluation.py -v
git add piu_annotate/transformer/evaluation.py tests/transformer/test_evaluation.py
git commit -m "feat: add shared limb-use evaluation metrics"
~~~

---

### Task 7: Implement the leak-free transformer

**Files:**
- Create: piu_annotate/transformer/model.py
- Create: tests/transformer/test_model.py

**Interfaces:**
- LimbTransformerConfig(mode, d_model=128, n_heads=4, n_layers=4, ff_dim=512, dropout=0.1).
- LimbTransformerOutput(teacher_logits, direct_logits, transition_logits).
- LeakFreeLabelContext.forward(hidden, labels, padding_mask).
- LimbTransformer.forward(batch, label_context).

- [ ] **Step 1: Write failing shape and leakage tests**

~~~python
def test_model_output_shapes(sequence_batch):
    model = LimbTransformer(LimbTransformerConfig("singles", 32, 4, 2, 64, 0.0))
    output = model(sequence_batch, sequence_batch["labels"])
    assert output.teacher_logits.shape == (2, 2, 2)
    assert output.direct_logits.shape == (2, 2, 2)
    assert output.transition_logits.shape == (2, 1, 2)

def test_target_context_label_cannot_change_own_logit(sequence_batch):
    torch.manual_seed(0)
    model = LimbTransformer(LimbTransformerConfig("singles", 32, 4, 1, 64, 0.0)).eval()
    a = sequence_batch["labels"].clone()
    b = a.clone(); b[0, 0] = 1 - b[0, 0]
    with torch.no_grad():
        out_a = model(sequence_batch, a).teacher_logits[0, 0]
        out_b = model(sequence_batch, b).teacher_logits[0, 0]
    torch.testing.assert_close(out_a, out_b, rtol=0, atol=0)
~~~

- [ ] **Step 2: Verify RED**

Expected: model module missing.

- [ ] **Step 3: Implement token/chart encoder**

Embed panel, action, each panel line state, within-row index, row size, level, binary flags, continuous missing flags; project continuous values. Sum projections into d_model, add sinusoidal position, then run pre-norm batch-first TransformerEncoder layers and padding masks.

- [ ] **Step 4: Implement static diagonal-masked label attention**

~~~python
class LeakFreeLabelContext(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.label_embedding = nn.Embedding(3, d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, hidden, labels, padding_mask):
        label_ids = torch.where(labels >= 0, labels, torch.full_like(labels, 2))
        context = hidden + self.label_embedding(label_ids)
        diagonal = torch.eye(hidden.shape[1], device=hidden.device, dtype=torch.bool)
        attended, _ = self.attention(hidden, context, context, attn_mask=diagonal,
            key_padding_mask=padding_mask, need_weights=False)
        return self.norm(hidden + attended)
~~~

No label-conditioned self-attention follows this layer.

- [ ] **Step 5: Verify CPU/CUDA GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_model.py tests/transformer/test_cuda_environment.py -v
git add piu_annotate/transformer/model.py tests/transformer
git commit -m "feat: add leak-free limb-use transformer"
~~~

---

### Task 8: Implement training and checkpoints

**Files:**
- Create: piu_annotate/transformer/training.py
- Create: cli/limbuse/train_transformer.py
- Create: tests/transformer/test_training.py

**Interfaces:**
- TrainingConfig with lr 3e-4, weight decay 1e-2, max batch tokens 8192, warmup 0.05, max epochs 50, patience 7, clip 1.0, loss weights 1/0.5/0.25.
- compute_losses, train_epoch, evaluate_epoch, save_checkpoint, load_checkpoint, train_model.

- [ ] **Step 1: Write failing loss/checkpoint tests**

~~~python
def test_losses_ignore_unknown_labels(model_output):
    labels = torch.tensor([[0, -1, 1]])
    mask = labels >= 0
    first = compute_losses(model_output, labels, mask)
    changed = labels.clone(); changed[0, 1] = 0
    second = compute_losses(model_output, changed, mask)
    torch.testing.assert_close(first.total, second.total)

def test_checkpoint_round_trip(tmp_path, tiny_model, normalization_stats):
    path = tmp_path / "best.pt"
    save_checkpoint(path, tiny_model, normalization_stats, "abc", 260831)
    loaded, stats, metadata = load_checkpoint(path, "singles", "abc")
    for expected, actual in zip(tiny_model.parameters(), loaded.parameters()):
        torch.testing.assert_close(expected, actual)
    assert metadata["seed"] == 260831
~~~

- [ ] **Step 2: Verify RED**

Expected: training APIs missing.

- [ ] **Step 3: Implement masked objectives**

~~~python
teacher = F.cross_entropy(output.teacher_logits[label_mask], labels[label_mask])
direct = F.cross_entropy(output.direct_logits[label_mask], labels[label_mask])
transition_mask = label_mask[:, :-1] & label_mask[:, 1:]
transition_labels = (labels[:, :-1] == labels[:, 1:]).long()
transition = (
    F.cross_entropy(output.transition_logits[transition_mask], transition_labels[transition_mask])
    if transition_mask.any() else teacher.new_zeros(())
)
total = teacher + 0.5 * direct + 0.25 * transition
~~~

- [ ] **Step 4: Implement optimizer loop**

Use AdamW, CUDA BF16 autocast, gradient clipping, linear warmup/cosine LambdaLR, lowest validation teacher NLL early stopping, atomic best.pt/last.pt, and history.csv. Checkpoints include config, normalization, mode, seed, dataset checksum, package versions.

- [ ] **Step 5: Implement CLI and smoke mode**

Arguments: --dataset_root, --output_root, --singles_or_doubles, --seed, --device, --resume, --smoke_batches. Smoke mode performs the requested number of batches but still writes a reloadable checkpoint.

- [ ] **Step 6: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_training.py -v
conda run -n piu-annotate python -m cli.limbuse.train_transformer --help
git add piu_annotate/transformer/training.py cli/limbuse/train_transformer.py tests/transformer
git commit -m "feat: train and checkpoint limb-use transformers"
~~~

---

### Task 9: Adapt the transformer to current tactics

**Files:**
- Modify: piu_annotate/ml/predictor.py
- Create: piu_annotate/transformer/adapter.py
- Create: tests/transformer/test_adapter.py

**Interfaces:**
- run_prediction_pipeline(cs, fcs, reasoner, tactics, verbose=False).
- TransformerTactician overrides predict_arrow, predict_arrowlimbs, predict_matchnext, predict_matchprev.
- predict_with_transformer(cs, model, normalization, verbose=False).

- [ ] **Step 1: Write failing extraction/adapter tests**

~~~python
def test_run_prediction_pipeline_uses_supplied_tactics(fake_chart_components):
    cs, fcs, reasoner, tactics = fake_chart_components
    _, returned_fcs, labels = run_prediction_pipeline(cs, fcs, reasoner, tactics)
    assert returned_fcs is fcs
    assert labels.shape == (len(fcs.pred_coords),)
    assert tactics.initial_predict_calls == 1
~~~

Also add a characterization fixture that records final labels for one checked-in chart with artifacts/models/120524 before refactoring.

- [ ] **Step 2: Verify RED**

Expected: run_prediction_pipeline import fails.

- [ ] **Step 3: Extract pipeline without changing stage order**

Move the current predictor body after component construction into run_prediction_pipeline. Keep width=5, n_iter=3 and every correction unchanged. Existing predict constructs original components and delegates. Assert the characterization labels are identical.

- [ ] **Step 4: Implement TransformerTactician**

Direct head initializes labels. predict_arrowlimbs supplies the candidate limb array to the context head. Transition probabilities are padded with a forced-false last boundary for matchnext and first boundary for matchprev. Support class, probability, and log-probability returns.

- [ ] **Step 5: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_adapter.py -v
git add piu_annotate/ml/predictor.py piu_annotate/transformer/adapter.py tests/transformer
git commit -m "feat: run transformer through limb tactics"
~~~

---

### Task 10: Implement unified evaluation CLI

**Files:**
- Modify: piu_annotate/transformer/evaluation.py
- Create: cli/limbuse/eval_transformer.py
- Create: tests/transformer/test_eval_cli.py

**Interfaces:**
- Six evaluators: LightGBM/transformer crossed with teacher_forced/cold_start/realistic.
- CLI arguments include --model_family, --evaluation_mode, --split, --singles_or_doubles, dataset/model/output paths, and --frozen_config for test.

- [ ] **Step 1: Write failing schema parity test**

~~~python
def test_model_families_share_prediction_schema(fake_lgbm_records, fake_transformer_records):
    lgbm = records_to_frame(fake_lgbm_records)
    transformer = records_to_frame(fake_transformer_records)
    assert list(lgbm.columns) == list(transformer.columns)
    assert set(lgbm.evaluation_mode) == {"teacher_forced"}
    assert set(transformer.evaluation_mode) == {"teacher_forced"}
~~~

- [ ] **Step 2: Verify RED**

Expected: evaluator functions/fixtures missing.

- [ ] **Step 3: Implement primary and cold-start evaluation**

LightGBM teacher forcing uses gold labels with -1 unknown context and center-excluding features. Transformer teacher forcing uses one diagonal-masked chart forward. Cold-start compares arrows_to_limb with the direct head. Synchronize CUDA before/after timing.

- [ ] **Step 4: Implement realistic evaluation**

Run clean LightGBM with existing predict and transformer with predict_with_transformer. Persist raw initial and final post-tactics records. Count impossible multihits/active-hold combinations and reasoned run-pattern violations without mutating predictions during measurement.

- [ ] **Step 5: Add test-split freeze guard**

Refuse --split test without frozen-config.json containing dataset checksum, model/checkpoint hashes, evaluation revision, metrics schema, and validation summary.

- [ ] **Step 6: Verify GREEN and commit**

~~~bash
conda run -n piu-annotate pytest tests/transformer/test_evaluation.py tests/transformer/test_eval_cli.py tests/transformer/test_adapter.py -v
git add piu_annotate/transformer/evaluation.py cli/limbuse/eval_transformer.py tests/transformer
git commit -m "feat: evaluate limb models through shared pipeline"
~~~

---

### Task 11: Generate canonical data and train/evaluate LightGBM

**Files:**
- Generate ignored: artifacts/limbuse-dataset-v1/
- Generate ignored: artifacts/models/limbuse-clean-v1/
- Generate ignored: artifacts/transformers/260831-v1/evaluation/lgbm/
- Modify code/tests only after a reproducing test for any integration defect.

- [ ] **Step 1: Run the complete suite**

Run: conda run -n piu-annotate pytest tests/transformer -v

Expected: all tests PASS.

- [ ] **Step 2: Build canonical data**

~~~bash
conda run -n piu-annotate python -m cli.limbuse.build_dataset \
  --source_root artifacts/manual-chartstructs \
  --output_root artifacts/limbuse-dataset-v1
~~~

Verify 855 unique input hashes, zero song leakage, group ratios within rounding, 1,285 canonical annotation characters audited (including 37 downpress targets), no canonical e/h, and every checksum. These counts are the expected result of newest-revision selection, not the pre-dedup source count.

- [ ] **Step 3: Train both unchanged LightGBM suites**

~~~bash
conda run -n piu-annotate python -m cli.limbuse.train_clean_lgbm --dataset_root artifacts/limbuse-dataset-v1 --output_root artifacts/models/limbuse-clean-v1 --singles_or_doubles singles
conda run -n piu-annotate python -m cli.limbuse.train_clean_lgbm --dataset_root artifacts/limbuse-dataset-v1 --output_root artifacts/models/limbuse-clean-v1 --singles_or_doubles doubles
~~~

Verify eight 100-tree files load and feature counts remain 616/673 singles and 821/878 doubles.

- [ ] **Step 4: Evaluate all LightGBM validation modes**

Run both modes through teacher_forced, cold_start, and realistic on val. Persist predictions, metrics, slices, runtimes, and violations.

- [ ] **Step 5: Freeze baseline configuration**

Write artifacts/transformers/260831-v1/evaluation/frozen-config.json with dataset checksum, eight model hashes, split/metrics schema, git revision, and validation artifact hashes.

- [ ] **Step 6: Fix only reproduced integration defects**

For any failure: add a failing test, implement the minimal fix, run the full suite, and commit code/tests only. Generated artifacts remain ignored.

---

### Task 12: Train transformer seeds on A100 and freeze checkpoints

**Files:**
- Generate ignored: artifacts/transformers/260831-v1/{singles,doubles}/{260831,260832,260833}/
- Modify code/tests only after reproduced defects.

- [ ] **Step 1: Smoke train each mode**

Run singles on cuda:0 and doubles on cuda:1 with --smoke_batches 1. Verify finite losses/gradients, BF16, checkpoint reload, and checksum.

- [ ] **Step 2: Train three seeds per mode**

For seeds 260831, 260832, 260833, launch singles on GPU 0 and doubles on GPU 1 concurrently, wait for both, then continue. Log stdout/stderr to each run directory. Never use GPU 3 (DGX Display).

- [ ] **Step 3: Validate six run artifacts**

Load every best.pt, check mode/seed/checksum, finite history, lowest-val-teacher-NLL selection, wall time, peak memory, and parameter count.

- [ ] **Step 4: Evaluate all validation modes**

Persist teacher-forced, cold-start, and realistic validation records for every seed. Aggregate mean/std without consulting test.

- [ ] **Step 5: Freeze transformer configuration**

Append six checkpoint hashes/configs, validation metrics, and selection rule to frozen-config.json. Make no subsequent model or metric changes before test.

---

### Task 13: Evaluate untouched test data and report

**Files:**
- Generate ignored: artifacts/transformers/260831-v1/evaluation/test/
- Create: markdown/260831-transformer-v1-eval.md

- [ ] **Step 1: Verify frozen hashes**

Recompute dataset, model, checkpoint, and evaluation-code hashes; compare all values to frozen-config.json. Abort on mismatch.

- [ ] **Step 2: Evaluate all test modes**

Run LightGBM and all transformer seeds, singles/doubles, teacher_forced/cold_start/realistic with --split test --frozen_config. Persist per-arrow records before aggregation.

- [ ] **Step 3: Write the report from persisted outputs**

Use these exact sections:

~~~markdown
# Limb-use Transformer v1 Evaluation

## Executive summary
## Canonical dataset, deduplication, masking, and split balance
## Experimental protocol
## Model configurations and parameter counts
## Training behavior and seed variability
## Primary teacher-forced comparison
## Cold-start comparison
## Realistic pipeline comparison
## Accuracy, calibration, and transition slices
## Physical constraints, runtime, throughput, and GPU memory
## Limitations
## Recommendation for v2
~~~

State explicitly that teacher-forced results are not deployable inference and quantify teacher-forced-to-realistic gaps.

- [ ] **Step 4: Run final verification**

~~~bash
conda run -n piu-annotate pytest tests/transformer -v
git diff --check
python -c "from pathlib import Path; text=Path('markdown/260831-transformer-v1-eval.md').read_text(); assert not any(word in text for word in ('T'+'BD', 'TO'+'DO', 'PLACE'+'HOLDER', 'NaN%'))"
~~~

Independently recompute every headline number from predictions.csv and verify all local Markdown links.

- [ ] **Step 5: Commit the report**

~~~bash
git add markdown/260831-transformer-v1-eval.md
git commit -m "docs: report limb-use transformer v1 evaluation"
~~~

- [ ] **Step 6: Keep the branch as-is**

Report final commit, test count, dataset checksum, artifact locations, GPU time, and conclusions. Do not merge, push, or present integration choices.
