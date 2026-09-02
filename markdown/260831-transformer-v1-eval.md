# Limb-use Transformer v1 Evaluation

Date: 2026-08-31

## Executive summary

Transformer v1 should **not** replace the current LightGBM limb-use system. On the untouched song-grouped test set, the selected Transformer reached 82.05% teacher-forced arrow accuracy on singles and 74.11% on doubles, versus 99.56% and 99.34% for the unchanged LightGBM baseline. The deficits were 17.51 and 25.23 percentage points. Three Transformer seeds gave small validation standard deviations, so this is a stable model-family/configuration gap rather than an unlucky seed.

The deployment-like pipeline narrows the difference because the existing tactics repair many Transformer predictions. Final realistic accuracy was 94.01% singles and 87.84% doubles for the Transformer, versus 97.61% and 97.57% for LightGBM. The Transformer nevertheless remained worse by 3.60 and 9.74 points and retained substantially more physical/run-pattern violations.

The clean data work is valuable independently of this result. The new immutable dataset reduces 961 source charts to 855 canonical charts, masks `e`/`h`, and assigns 434 song groups reproducibly to train/validation/test. All comparisons below use the same canonical charts, known-target policy, per-arrow records, metrics code, and tactics.

The recommendation is to retain the clean LightGBM baseline. A v2 neural experiment should first close representation and inference-parity gaps—especially same-panel history, local transition structure, and realistic noisy-label context—before increasing model size.

## Canonical dataset, deduplication, masking, and split balance

The canonical artifact is [`artifacts/limbuse-dataset-v1`](../artifacts/limbuse-dataset-v1), with dataset checksum `bf87a42879151293ec76ea29fa2f20d6bbfb73f455012313002dc97c913791ad`. Canonicalization groups sources by chart-input hash, chooses the newest revision deterministically, masks annotation symbols `e` and `h` to unknown (`?`), and assigns complete song groups using seed 260831 and a 70/15/15 ratio.

| Split | Song groups | Charts | Singles arrows | Doubles arrows | All arrows |
|---|---:|---:|---:|---:|---:|
| Train | 304 | 612 | 150,329 | 258,633 | 408,962 |
| Validation | 65 | 122 | 23,991 | 57,674 | 81,665 |
| Test | 65 | 121 | 25,985 | 49,447 | 75,432 |
| Total | 434 | 855 | 200,305 | 365,754 | 566,059 |

The source snapshot contained 961 charts. Canonicalization removed 106 redundant or conflicting copies, including 72 duplicate sources and 66 conflict candidates recorded in the manifest audit. It masked 1,285 `e`/`h` annotation characters; 37 were downpress targets. Those targets remain in the chart context as unknown but are excluded from training loss and every metric. Therefore the scored test sets contain 25,980 singles arrows and 49,443 doubles arrows. No canonical `e` or `h` remains and no song group crosses splits.

The level mix is weighted toward difficult charts. Of 855 charts, 282 are level 20–24 and 47 are level 25+, while the test split contains 47 and 6 charts in those bands. This matters because the Transformer gap generally grows with chart level and length.

## Experimental protocol

The primary comparison is teacher forcing because it most closely matches how the label-conditioned LightGBM model and Transformer context block are trained. At target arrow `i`, both may consume ground-truth limb labels around `i`, but the target's own label is excluded. This is an oracle-context diagnostic and **not deployable inference**.

The current LightGBM system is bidirectional and non-autoregressive. Its flattened feature window contains 20 past and 20 future arrows, and `arrowlimbs_to_limb` additionally consumes candidate/gold labels on both sides of the target. At realistic inference, the chart is proposed and refined as a whole sequence by the reasoner, candidate scoring, local search, and hard tactics; labels are not emitted irrevocably from left to right.

Three evaluation modes separate model and pipeline effects:

- `teacher_forced`: gold neighboring limb context, excluding the target.
- `cold_start`: chart-only `arrows_to_limb` for LightGBM or the Transformer's direct head, with no limb context.
- `realistic`: the cold-start proposal passed through the existing whole-chart tactics; both raw and post-tactics records are retained.

The comparison uses one fixed song-grouped split. Model selection used validation only: among seeds 260831–260833, the checkpoint with lowest persisted teacher-forced validation NLL was selected separately for singles and doubles. This selected seed 260832 for singles and 260831 for doubles. Dataset, baseline models, selected checkpoints, evaluation source hashes, and validation metric hashes were frozen before the test guard allowed any test chart to be read. To limit compute and test-set reuse, seed variance is reported on validation and only the preselected checkpoint per mode was evaluated on test.

## Model configurations and parameter counts

The clean LightGBM baseline preserves the existing four binary tasks per chart mode, feature generation, categorical declarations, binary objectives, boundary forcing, and default 100 trees:

| Mode | Chart-only/match features | Label-conditioned features | Models |
|---|---:|---:|---:|
| Singles | 616 | 673 | 4 × 100 trees |
| Doubles | 821 | 878 | 4 × 100 trees |

The Transformer is a small bidirectional encoder-only tagger trained separately by mode. It has four pre-norm encoder layers, width 128, four attention heads, a 512-unit feed-forward block, dropout 0.1, sinusoidal positions, and full non-causal attention. Singles has 882,950 parameters and doubles 888,070.

One token represents one tap or hold-start downpress. Its representation sums learned embeddings for panel, action, each 5- or 10-panel line state, within-row position, row size, chart level, six binary flags, and four continuous-feature missingness flags; normalized continuous timing/beat features are linearly projected. The binary features capture active hold/release, prior-only release, bracketability, repeated neighboring lines, and multihit structure. Continuous features cover same-panel elapsed time, prior-downpress elapsed time, beat delta, and time delta. Normalization is fit only on training charts.

The chart encoder feeds a chart-only direct limb head and an auxiliary same/alternate transition head. A single static label cross-attention block supplies the teacher-forced head. Its diagonal mask prevents `y_i` from reaching prediction `i`; label-conditioned values do not recur through encoder self-attention. Loss weights are 1.0 teacher, 0.5 direct, and 0.25 transition. Training uses AdamW, learning rate 3e-4, weight decay 0.01, 5% warmup, gradient clipping at 1.0, BF16 on A100, at most 50 epochs, and patience 7.

## Training behavior and seed variability

| Mode | Seed | Best epoch | Best validation teacher NLL | Selected |
|---|---:|---:|---:|---|
| Singles | 260831 | 27 | 0.346500 | No |
| Singles | 260832 | 45 | 0.339866 | Yes |
| Singles | 260833 | 45 | 0.340188 | No |
| Doubles | 260831 | 50 | 0.437298 | Yes |
| Doubles | 260832 | 50 | 0.439809 | No |
| Doubles | 260833 | 50 | 0.439294 | No |

All six best checkpoints reload with the expected mode, seed, dataset checksum, finite history, and parameter count. The singles 260831 run stopped after 34 epochs; the other runs completed 50.

Validation variability was small:

| Mode | Evaluation | Accuracy mean ± sample SD across seeds | Chart-macro mean |
|---|---|---:|---:|
| Singles | Teacher-forced | 83.13% ± 0.16% | 83.96% |
| Singles | Cold-start | 82.74% ± 0.10% | 83.63% |
| Singles | Realistic final | 93.86% ± 0.22% | 94.45% |
| Doubles | Teacher-forced | 76.65% ± 0.25% | 76.59% |
| Doubles | Cold-start | 75.48% ± 0.11% | 75.40% |
| Doubles | Realistic final | 87.07% ± 0.18% | 87.29% |

The narrow spread makes additional seed search unlikely to reverse the comparison. Doubles was still improving slowly at epoch 50, but its roughly 25-point teacher-forced gap is too large to attribute to early stopping.

## Primary teacher-forced comparison

These are untouched test results. Accuracy is arrow-micro; macro is the unweighted mean of per-chart accuracies.

| Mode | Model | Accuracy | Chart macro | NLL | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| Singles | LightGBM | **99.56%** | **99.57%** | **0.0178** | **0.0039** | 0.0068 |
| Singles | Transformer | 82.05% | 83.00% | 0.3522 | 0.1138 | **0.0057** |
| Doubles | LightGBM | **99.34%** | **99.35%** | **0.0241** | **0.0054** | 0.0102 |
| Doubles | Transformer | 74.11% | 74.27% | 0.4697 | 0.1610 | **0.0057** |

The Transformer deficit is 17.51 points for singles and 25.23 for doubles. Its low ECE does not indicate a strong classifier: its probabilities are comparatively well matched to a much higher error rate, while LightGBM is both much more accurate and sharper. NLL and Brier therefore favor LightGBM overwhelmingly.

Teacher forcing is especially favorable to the LightGBM label-conditioned model: it sees 57 engineered label-context fields populated from ground truth. The result establishes that Transformer v1 did not learn a competitive substitute for that bidirectional conditional model; it does not estimate deployable end-to-end accuracy.

## Cold-start comparison

| Mode | Model | Accuracy | Chart macro | NLL | Brier |
|---|---|---:|---:|---:|---:|
| Singles | LightGBM | **96.06%** | **95.90%** | **0.1147** | **0.0314** |
| Singles | Transformer | 81.82% | 82.88% | 0.3807 | 0.1199 |
| Doubles | LightGBM | **94.94%** | **95.00%** | **0.1413** | **0.0387** |
| Doubles | Transformer | 72.86% | 72.96% | 0.4956 | 0.1695 |

Removing gold label context costs the selected Transformer only 0.23 points on singles and 1.25 points on doubles relative to teacher forcing. Its label-context block is therefore contributing little. LightGBM drops 3.50 and 4.40 points, showing that its specialized label-conditioned features carry substantial useful information.

## Realistic pipeline comparison

| Mode | Model | Raw accuracy | Final accuracy | Final chart macro | Raw → final | Final violations |
|---|---|---:|---:|---:|---:|---:|
| Singles | LightGBM | **96.06%** | **97.61%** | **97.23%** | +1.54 pp | **8** |
| Singles | Transformer | 81.82% | 94.01% | 94.66% | +12.19 pp | 130 |
| Doubles | LightGBM | **94.94%** | **97.57%** | **97.44%** | +2.64 pp | **27** |
| Doubles | Transformer | 72.86% | 87.84% | 88.11% | +14.98 pp | 419 |

The existing tactics are doing most of the work for the Transformer: they recover 12.19 points on singles and 14.98 on doubles, versus 1.54 and 2.64 for LightGBM. Even after that recovery, Transformer final accuracy is lower by 3.60 points on singles and 9.74 on doubles.

Relative to the primary teacher-forced diagnostic, LightGBM realistic-final accuracy is lower by 1.95 points singles and 1.76 points doubles. Transformer realistic-final accuracy is paradoxically higher by 11.96 and 13.73 points because the realistic pipeline applies strong rules to a weak direct head. These are different information settings, so the increase is not evidence that noisy inference is better than oracle context; it shows that the hand-written pipeline dominates Transformer v1.

Raw-to-final measured violations fell from 137 to 8 for LightGBM singles and 708 to 27 for LightGBM doubles. For the Transformer they fell from 619 to 130 and 1,646 to 419. The tactician materially helps both, but leaves the Transformer with 16× and 15.5× as many violations as the baseline. Warnings also identify a few impossible hold lines for which no valid alternate exists; those require manual review rather than silent mutation.

Final probabilities are hard labels encoded as 0 or 1, so their NLL and ECE are not comparable to calibrated raw-model probabilities. The report uses final accuracy, transitions, and constraint counts for realistic output quality.

## Accuracy, calibration, and transition slices

Teacher-forced transition metrics expose the largest qualitative weakness:

| Mode | Model | Same-transition F1 | Alternate-transition F1 |
|---|---|---:|---:|
| Singles | LightGBM | **0.9700** | **0.9955** |
| Singles | Transformer | 0.4408 | 0.8096 |
| Doubles | LightGBM | **0.9541** | **0.9932** |
| Doubles | Transformer | 0.3378 | 0.6989 |

The auxiliary transition head did not produce a representation competitive with the two dedicated LightGBM match models. This likely contributes directly to the poor raw whole-chart patterns.

The Transformer also degrades with difficulty and sequence length. Singles teacher-forced accuracy falls from 86.47% at levels 1–9 to 80.43% at levels 20–24, and from 86.56% on 128–255-arrow charts to 80.92% on 512+ arrows. Doubles falls from 77.67% at levels 1–9 to 73.73% at levels 20–24; its 512+ accuracy is 73.72%. LightGBM remains at approximately 99% in every one of these bands.

Physical structure creates easier Transformer subsets. Singles accuracy is 94.74% on multihit arrows versus 78.64% on single hits, 92.34% with an active hold versus 81.38% without one, and 92.95% on bracketable rows versus 79.79% otherwise. Doubles shows the same pattern: 90.93% multihit versus 69.41% single hit, 93.56% active-hold versus 72.97% no-active-hold, and 90.44% bracketable versus 70.79% not bracketable. These cases have strong physical constraints that narrow the correct assignment. The weak unconstrained single-hit majority is the central modeling problem.

Tap versus hold-start accuracy is similar within each mode: 82.10% versus 81.72% for singles and 74.01% versus 74.64% for doubles. Hold action type itself is therefore not the dominant failure source.

## Physical constraints, runtime, throughput, and GPU memory

| Mode | Model/evaluation | Total time | Inference throughput | Peak CUDA memory |
|---|---|---:|---:|---:|
| Singles | LightGBM teacher-forced | 4.43 s | 555,909 arrows/s | CPU |
| Singles | Transformer teacher-forced | 0.92 s | 29,043 arrows/s | 127 MiB |
| Doubles | LightGBM teacher-forced | 8.52 s | 694,117 arrows/s | CPU |
| Doubles | Transformer teacher-forced | 1.19 s | 42,746 arrows/s | 152 MiB |
| Singles | LightGBM realistic | 14.39 s | 3,092 arrows/s | CPU |
| Singles | Transformer realistic | 25.33 s | 1,350 arrows/s | 127 MiB |
| Doubles | LightGBM realistic | 30.95 s | 2,729 arrows/s | CPU |
| Doubles | Transformer realistic | 80.14 s | 729 arrows/s | 152 MiB |

The throughput field times inference separately, while total time also includes data preparation and artifact work; this explains why total arrows divided by total seconds differs from the listed inference throughput. Realistic processing is dominated by chart-level tactics rather than a single model forward pass. Despite using an A100, Transformer realistic inference is 1.9× slower for singles and 3.7× slower for doubles than the CPU LightGBM pipeline in this run.

Training used four local NVIDIA A100-SXM4-80GB devices with BF16. The six-seed sweep completed in about 8.5 minutes of observed wall time with overlapping jobs. Exact per-run GPU time and training peak memory were not instrumented; log timestamps provide only an upper bound of roughly 21 GPU-minutes in aggregate because one output file was created before a relaunched job. Evaluation peak allocations were modest, so memory capacity was not a binding constraint.

## Limitations

- This is one deterministic song-group split, not cross-validation. There are only 434 independent song groups despite 566,059 arrow tokens.
- Only the validation-selected checkpoint per mode was opened on test. Three-seed variability is validation-only, deliberately reducing compute and repeated test exposure.
- Teacher-forced scores require ground-truth neighboring limbs and cannot describe production inference.
- Final tactics emit hard 0/1 probabilities; final NLL and calibration are consequently unsuitable for model comparison.
- The Transformer has full attention and sequence bucketing but no relative-position attention, panel-reflection augmentation, pretrained representation, or noisy/masked-label training.
- The teacher-context block's small gain shows that its implementation is leak-free but ineffective; this experiment does not test corruption-trained iterative refinement.
- The baseline's near-perfect teacher-forced result is partly the intended strength of highly specific engineered features plus oracle neighbor labels. It should not be compared with historical arrow-random-split numbers, but it was evaluated here without chart/song leakage and therefore remains the correct v1 baseline.
- Training wall time and peak training memory were not persisted in checkpoint metadata, so only observed sweep time and evaluation memory are reported.

## Recommendation for v2

Do not promote Transformer v1. Keep the clean LightGBM suite and immutable dataset as the production/reference path.

A worthwhile v2 should be a targeted parity experiment rather than a larger generic encoder:

1. Strengthen the chart-only representation with explicit relative offsets, same-panel limb/history state, and local ±20 context features matching what LightGBM exploits.
2. Replace perfect-label-only context with masked/corrupted ground-truth labels during training, then evaluate fixed-round iterative refinement. This directly targets the teacher-forcing-to-realistic mismatch.
3. Train or decode transitions as a structured objective instead of relying on a weak auxiliary classifier; preserve hard multihit/hold constraints.
4. Measure raw, intermediate, and final tactic stages so learned-model progress is not confused with rule-based recovery.
5. Add training runtime/peak-memory telemetry and paired per-chart confidence intervals before the next promotion decision.

The promotion gate should require improvement over LightGBM in realistic final chart-macro accuracy without increasing violations. Transformer v1 misses that gate by a wide margin, especially on doubles and unconstrained single-hit arrows.
