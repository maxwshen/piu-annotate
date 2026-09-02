# Limb-use model and transformer-upgrade survey

Date: 2026-08-31

## Executive summary

The current limb-use system is not one LightGBM classifier. It is a hybrid structured predictor containing eight checked-in LightGBM models (four each for singles and doubles), a hand-written pattern reasoner, candidate-sequence scoring, local search, and hard physical corrections. The learned models operate on one downpress arrow at a time, but each example contains a symmetric window of 20 prior and 20 future arrows. One model additionally sees the candidate limb labels on both sides of the target. Consequently, this is **bidirectional, non-causal whole-chart prediction**, not autoregressive left-to-right prediction. Candidate predictions are reused as inputs, but they are updated and scored as a complete sequence rather than generated one at a time.

The current `artifacts/manual-chartstructs/` checkout contains 961 included charts and 628,203 labeled downpress arrows: 378 singles charts / 226,751 arrows and 583 doubles charts / 401,452 arrows. This is enough for a small transformer trained from scratch, but it is only 961 independent sequences and contains 72 exact redundant files. A large transformer is not justified.

The first upgrade should be an evaluation/data upgrade, not an architecture change. The current code randomly splits concatenated arrows 90/10. Nearly identical, heavily overlapping windows from every chart therefore occur in both partitions, and exact duplicate charts can cross the split. Any reported held-out score from this split is optimistic. Deduplicate first and split by song (or at minimum by chart) before comparing models.

After that, the strongest low-risk transformer candidate is a small **bidirectional encoder-only model** over the downpress sequence, with one left/right head per token and an auxiliary same/alternate transition head. It should initially retain the existing rule-based reasoner and final physical corrections. A second experiment can condition on partially masked/noised limb labels and iteratively refine them, which is the transformer analogue closest to the current `arrowlimbs_to_limb` model without its gold-label-versus-predicted-label mismatch. A causal autoregressive decoder is worth an ablation, but is not the recommended default for an offline task in which the whole chart is known.

## Scope and measurement method

This report traces the current checkout's training path beginning at [`cli/limbuse/train_lgbm.py`](../cli/limbuse/train_lgbm.py), feature construction in [`piu_annotate/ml/featurizers.py`](../piu_annotate/ml/featurizers.py) and [`piu_annotate/ml/datapoints.py`](../piu_annotate/ml/datapoints.py), and inference in [`piu_annotate/ml/predictor.py`](../piu_annotate/ml/predictor.py), [`piu_annotate/ml/tactics.py`](../piu_annotate/ml/tactics.py), and [`piu_annotate/reasoning/reasoners.py`](../piu_annotate/reasoning/reasoners.py).

Dataset counts were measured directly from every CSV recursively under `artifacts/manual-chartstructs/`, excluding any path containing `exclude`, exactly as the training crawler does. A prediction example is each `1` or `2` symbol (tap or hold start) in `Line with active holds`; hold releases are not prediction targets. Counts describe the repository at 2026-08-31.

The current shell environment does not have the repository's `loguru` dependency, so the full trainer was not executed. Dataset measurements independently implement the short, deterministic CSV-to-prediction-coordinate rule in `ChartStruct.get_prediction_coordinates`; all 961 included CSVs parsed successfully. Checked-in model headers were inspected to verify feature dimensions and tree counts.

## Current training pipeline

`train_lgbm.py` recursively collects CSVs, skips directories whose path contains `exclude`, filters to singles or doubles, featurizes all charts, concatenates all arrow examples, and trains four binary classifiers. The script defaults to singles, so producing the complete suite requires separate singles and doubles runs.

| Model | Target | Inputs | Role at inference |
|---|---|---|---|
| `arrows_to_limb` | left = 0, right = 1 | Arrow/chart features in a +/-20-arrow window | Initial independent label proposal |
| `arrowlimbs_to_limb` | left/right | Same features plus candidate neighbor labels | Refines proposals and scores candidate label sequences |
| `arrows_to_matchnext` | whether this label equals the next label | Arrow/chart window | Scores same-foot versus alternating transitions |
| `arrows_to_matchprev` | whether this label equals the previous label | Arrow/chart window | Scores the same transition in the reverse alignment |

Each classifier uses LightGBM's binary objective and binary log loss. `lgb.train` is called without an explicit boosting-round count, so the checked-in artifacts contain LightGBM's default 100 trees. There is no hyperparameter search, early stopping, class weighting, or model calibration. The split is `train_test_split(..., test_size=0.1, random_state=0)` on arrows, after charts have been concatenated. Training and test arrow accuracies are printed but not stored with the model.

The checked-in [`artifacts/models/120524/model-config.yaml`](../artifacts/models/120524/model-config.yaml) loads four models for each mode:

| Mode | Base/match feature count | Label-conditioned feature count | Models | Trees/model |
|---|---:|---:|---:|---:|
| Singles | 616 | 673 | 4 | 100 |
| Doubles | 821 | 878 | 4 | 100 |

The model and training defaults contain absolute `/home/maxwshen/...` paths. In another checkout, training requires passing `--manual_chart_struct_folder artifacts/manual-chartstructs` and an appropriate output directory/config. Model files also do not record a data manifest or content hash. The artifact name `120524` suggests that the checked-in models predate the `121724` and `122824` data directories; the current corpus through `120524` is 940 charts / 607,972 arrows, versus 961 / 628,203 now. This historical training-set inference cannot be proved from the model files, so the current models should not be assumed to have consumed all current artifacts.

## Dataset overview

### Size and balance

The included CSV files occupy approximately 39 MiB. Another 334 CSVs live under `exclude/` and are ignored.

| Statistic | Singles | Doubles | Total |
|---|---:|---:|---:|
| Included charts | 378 | 583 | 961 |
| Chart rows | 227,999 | 394,456 | 622,455 |
| Labeled downpress arrows | 226,751 | 401,452 | 628,203 |
| Left after current label mapping | 112,683 (49.7%) | 200,503 (49.9%) | 313,186 |
| Right | 114,068 (50.3%) | 200,949 (50.1%) | 315,017 |
| Median arrows/chart | 595 | 670 | -- |
| Mean arrows/chart | 600 | 689 | -- |
| 90th percentile arrows/chart | 875 | 1,009 | -- |
| Minimum / maximum arrows/chart | 124 / 1,778 | 67 / 2,762 | -- |
| Median chart level | 17 | 20 | -- |
| Level range | 3-26 | 6-28 | -- |
| Rows with multiple downpresses | 21,745 | 42,243 | 63,988 |
| Hold starts | 34,736 | 62,325 | 97,061 |

The primary left/right target needs no class reweighting. The transition targets are imbalanced: approximately 14.3% of singles and 15.2% of doubles examples match the adjacent limb; the rest alternate. The first/last chart boundary is forced to `False` for the previous/next target respectively.

The raw labels contain 41 `e` (either-foot) and 2 `h` (hand) downpresses in addition to `l` and `r`. [`LimbLabel.from_limb_annot`](../piu_annotate/ml/datapoints.py) maps both `e` and `h` to class 0 (left), so the binary counts above follow actual training behavior. There are no unknown downpress labels in the included files. Although only 43 examples are affected, silently treating either/hand as left is semantically questionable; these should be masked from supervised loss or modeled explicitly.

### Independence and duplication

The 628,203 token count overstates effective sample size because arrows within a chart are strongly correlated and adjacent examples share 40 of 41 context positions. There are only 961 chart sequences.

A SHA-256 over chart times, note lines, and downpress labels found 71 duplicate groups containing 72 redundant files (41 singles and 31 doubles). Removing redundant copies would leave 889 exact-unique charts and remove 35,420 repeated arrow examples. Many are duplicates across `piucenter-manual-090624` and later dated folders.

Metadata is incomplete for 149 charts. For the other 812, `shortname` identifies 704 values. The same `ssc_file` legitimately contains multiple difficulties, so its repeated occurrence is useful for constructing a **song-level** split rather than identifying duplicate charts.

### What one arrow token contains

With default settings, hold-release-only rows are not tokens. Each tap/hold-start arrow is a token; simultaneous arrows become consecutive tokens in panel order and repeat the same line-level attributes.

The primitive token has 15 features for singles and 20 for doubles:

1. Categorical panel position and arrow symbol (`1` tap or `2` hold start).
2. Whether the line has an active hold or release, and whether the immediately prior row consists only of a release on this panel.
3. Time since this panel was last used, and time since the previous downpress row.
4. Number of downpresses in the line and whether the line is physically bracketable.
5. Whether the downpress line repeats the previous or next downpress line.
6. The complete 5-panel or 10-panel `Line with active holds`, one categorical feature per panel. Values encode empty, tap, hold start, hold release, or active hold.

The featurizer flattens these primitives for positions -20 through +20 and appends chart level. Out-of-chart positions are `NaN`. Hence:

- singles: `41 * 15 + 1 = 616` features;
- doubles: `41 * 20 + 1 = 821` features.

The label-conditioned model adds:

- the candidate limb for the 20 preceding and 20 following arrows, excluding the target (40 features); and
- in a +/-8 window, the candidate limb previously used on each token's same panel (17 features).

This produces 673 singles or 878 doubles features. During training these 57 fields come from gold annotations. During inference they come from reasoner/model candidates, producing a teacher-forcing or exposure mismatch.

## Is the current model autoregressive or bidirectional?

**It is bidirectional and non-autoregressive.** More precisely, it is a local bidirectional classifier suite used as an energy-like scorer inside structured search.

- Every base model sees 20 future arrows as well as 20 past arrows. `line_repeats_next_downpress_line` is also explicitly future-derived.
- The label-conditioned model sees candidate limb labels on both sides of the target. It removes only the target's own label.
- All initial labels are proposed in parallel. No label is emitted left-to-right and then irrevocably fed to the next step.
- The complete candidate sequence is scored by summing per-arrow conditional log probabilities plus next/previous transition log probabilities.
- Tactics flip individual labels and sections, run a width-5 / three-iteration beam-like local search, compare whole candidate sequences, and finally correct physically impossible multihits/holds.

Calling this simply “independent classification” would therefore also be misleading. The first classifier is locally independent conditional on chart context, but the final result depends on predicted labels across the chart, global candidate scoring, pattern rules, and constraints. The conditional scores are not a normalized joint probability of an entire label sequence; “pseudo-likelihood/energy-like structured refinement” is the closest description.

The full flow is:

```text
chart -> handcrafted arrow tokens (+/-20 context)
      -> pattern reasoner proposals
      -> arrows_to_limb initial labels
      -> arrowlimbs_to_limb parallel refinement
      -> candidate score = label-conditioned score + transition scores
      -> flips, jack fixes, local beam search, double-step fixes
      -> hold/multihit/low-level-bracket hard corrections
      -> final whole-chart limb labels
```

## Evaluation risks in the current baseline

The present split cannot answer whether a transformer is better:

1. **Arrow-level leakage.** A random arrow split puts the same chart in training and validation. Since adjacent samples have nearly identical +/-20 windows, validation examples directly overlap training examples.
2. **Duplicate leakage.** Exact copies are not grouped and may occur on both sides of the split.
3. **No untouched test set.** The folder evaluator runs the full production pipeline over the same manual-artifact tree; it is useful for diagnostics but not a held-out benchmark.
4. **Micro averaging dominates long charts.** Printed arrow accuracy weights a 2,762-arrow chart about 22 times more than a 124-arrow chart.
5. **Teacher-forcing mismatch.** The label-conditioned model is trained with perfect neighbor labels but evaluated using noisy candidates.
6. **Incomplete metrics.** Arrow accuracy does not measure same/alternate transitions, physical impossibilities, run consistency, chart-level variance, calibration, or inference time.

These issues matter more than the initial model family. A transformer evaluated on a clean split could appear worse than the current leaked LightGBM number while actually generalizing better.

## Transformer design options

### Option A: bidirectional encoder-only tagger — recommended first

Encode the complete downpress sequence with non-causal self-attention and attach a two-class left/right head to every token. Add an auxiliary binary head over adjacent hidden-state pairs for same-versus-alternate limb use. This directly subsumes the three chart-only LightGBM tasks, shares representation learning among them, predicts all positions in parallel, and matches the offline whole-chart setting.

Start small: about 4 encoder blocks, hidden size 128, 4 heads, feed-forward size 512, and dropout around 0.1. The encoder stack itself is approximately 0.8 million parameters, with input embeddings and heads adding relatively little; that scale is appropriate for 961 sequences. Train singles and doubles separately for the fairest comparison; only then test a unified model with a mode embedding and a 10-panel representation.

The original Transformer establishes self-attention as a parallel sequence architecture ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)); BERT is the standard example of jointly conditioning every layer on left and right context ([Devlin et al., 2018](https://arxiv.org/abs/1810.04805)). This proposal uses those architectural ideas, not a pretrained natural-language model: PIU tokens do not share useful vocabulary or semantics with text.

Full attention is a reasonable first benchmark. Median sequences are roughly 600-670 tokens and 90% are below roughly 875-1,009. The 2,762-token maximum has 7.6 million token pairs per attention head/layer, so length bucketing, small batches, and gradient accumulation will be necessary. If profiling shows the long tail is prohibitive, use overlapping chunks or local/global attention; do not add a specialized efficient-attention implementation preemptively.

### Option B: masked-label denoising and iterative refinement — recommended second

Give the encoder an optional label-state embedding (`left`, `right`, `mask/unknown`) at each token. During training, randomly mask or corrupt a substantial subset of gold limb labels and predict the hidden/corrupted labels. At inference, first predict all labels without label inputs, then mask/revisit low-confidence or constraint-violating positions for a fixed number of parallel refinement rounds.

This is the closest principled successor to `arrowlimbs_to_limb`: it learns to use labels on both sides, but it is explicitly trained under missing/noisy conditions rather than only perfect gold neighbors. BERT-style masked modeling supplies bidirectional conditional training, and Mask-Predict demonstrates fixed-round parallel iterative decoding from partially masked targets ([Ghazvininejad et al., 2019](https://arxiv.org/abs/1904.09324)).

The important safeguard is corruption training. Feeding all gold neighbor labels while hiding only the center would reproduce the current exposure mismatch and could let the model solve an unrealistically easy task.

### Option C: causal autoregressive decoder — useful ablation, not default

Factor the output as `p(y_i | chart, y_<i)` and emit limbs from the start of the chart to the end. The chart itself can still be encoded bidirectionally; only output-label attention must be causal. This provides a normalized conditional sequence likelihood and naturally models previous-limb state.

Its costs are sequential inference, error propagation, and an arbitrary dependence on token ordering for simultaneous arrows. It also withholds future limb assignments that the current system deliberately exploits. Causal decoding becomes attractive only if streaming annotation is a product requirement or if it wins clean held-out evaluation.

### Option D: learned global energy / constrained decoder — later research

A model can score a complete chart-and-label candidate and optimize labels iteratively, closely mirroring today's `Tactician`. Structured Prediction Energy Networks are a general precedent for learned high-order output energies with iterative inference ([Belanger and McCallum, 2015](https://arxiv.org/abs/1511.06350)). This route is flexible but makes training and inference substantially harder to stabilize and evaluate. It should follow, not precede, the encoder and masked-refinement baselines.

## Proposed token representation

Preserve information from the current feature set while avoiding the 41-position flattening:

- learned embeddings for panel position, action type, mode, and per-panel line state;
- a representation of all active/released holds, either summed panel-state embeddings or a small line encoder;
- continuous features for `log1p(time since prior downpress)`, `log1p(time since same-panel use)`, beat delta, downpress count, and chart level;
- flags for bracketability and repeated previous/next line;
- absolute token position plus relative token-distance attention; relative representations explicitly model distances between sequence elements ([Shaw et al., 2018](https://arxiv.org/abs/1803.02155));
- a shared row/event embedding or row-relative feature so simultaneous arrows are recognized as one multihit rather than merely adjacent tokens.

Time and beat deserve separate encodings from token index: two arrows can be adjacent in the downpress sequence but separated by very different real time, while simultaneous arrows have zero time difference. Do not discard the existing engineered timing features in the first neural baseline; ablate them later.

A line-token representation with multiple arrow outputs is conceptually cleaner for jumps/brackets, but creates variable-cardinality outputs and more migration work. Arrow tokens plus explicit shared-row identity are the better first experiment.

## Data and evaluation protocol required before modeling

1. **Deduplicate before splitting.** Hash normalized timing, note lines, and annotations. Keep one canonical copy of each exact chart.
2. **Create immutable group splits.** Prefer grouping by normalized `ssc_file` so all difficulties for a song remain together. Fall back to title/artist and then normalized chart identity for missing metadata. Store the manifest in the repository.
3. **Use train/validation/test groups.** A 70/15/15 or 80/10/10 song-group split is reasonable. Stratify approximately by singles/doubles and level bands. Never tune on test.
4. **Retrain LightGBM unchanged on the clean split.** This is the real baseline. Also report a chart-only grouped split if distinguishing unseen-chart from unseen-song generalization is useful.
5. **Report multiple views:**
   - arrow micro accuracy and negative log likelihood;
   - chart-macro accuracy with distribution/quantiles;
   - same/alternate transition F1 or balanced accuracy;
   - accuracy by mode, level band, holds, multihits, brackets, and chart length;
   - impossible multihit/active-hold and run-pattern violation rates before and after tactics;
   - per-chart inference latency and peak memory.
6. **Separate model and pipeline effects.** Evaluate raw model output, after `PatternReasoner`, and after final tactics. Otherwise a model improvement can be hidden—or a regression repaired—by rules.
7. **Handle `e`/`h` deliberately.** Mask these 43 targets initially, or define a multi-label/extra-class policy; do not silently call them left.

For data augmentation, horizontal panel reflection paired with left/right label swapping is promising and physically meaningful, but should be validated carefully for the 5- and 10-panel layouts and all hold states. Time reversal is not a safe augmentation because play direction and hold start/release semantics are asymmetric.

## Recommended experiment ladder

Run each step on exactly the same fixed split and stop if it does not improve chart-macro performance or constraint behavior.

1. **Clean LightGBM baseline:** current features, four models, current postprocessor.
2. **Encoder with current primitive features:** small bidirectional transformer, per-token limb head, no label inputs, current postprocessor.
3. **Add transition auxiliary loss:** predict same/alternate once rather than keeping two redundant directional models.
4. **Representation ablations:** learned line/panel embeddings, explicit shared-row encoding, timing/beat encodings, chart-level feature.
5. **Masked-label refinement:** corruption-trained label embeddings and 1-3 fixed inference rounds.
6. **Rule ablations:** determine which reasoner/tactic stages still add value and retain hard physical corrections unless the neural model makes them unnecessary on held-out data.
7. **Only if needed:** causal decoder, unified singles/doubles training, or long-sequence attention variants.

A sensible promotion gate is statistically reliable improvement in chart-macro accuracy on the untouched song-level test set, no increase in physical-rule violations after postprocessing, and acceptable latency on the longest charts. Exact thresholds should be chosen after the clean LightGBM baseline establishes variance across several training seeds.

## Bottom line

A transformer is plausible here because limb selection is genuinely sequential and the current pipeline already benefits from bidirectional chart and label context. The dataset is large in tokens but modest in independent charts, so the opportunity is **better sequence representation and shared multi-task learning**, not scale.

The highest-confidence plan is:

1. fix provenance, deduplication, and song-grouped evaluation;
2. train a small bidirectional encoder tagger while preserving current constraints;
3. add corruption-trained masked-label refinement if the simple encoder plateaus;
4. treat causal autoregression and learned global energy decoding as comparisons, not assumptions.

Without the first step, an apparent architecture win would not be trustworthy.
