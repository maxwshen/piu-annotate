import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import piu_annotate.ml.predictor as predictor_module
import piu_annotate.transformer.adapter as adapter_module
from piu_annotate.formats.chart import ChartStruct
from piu_annotate.ml.featurizers import ChartStructFeaturizer
from piu_annotate.ml.models import LGBModel
from piu_annotate.ml.predictor import predict, run_prediction_pipeline
from piu_annotate.transformer.adapter import (
    TransformerTactician,
    predict_with_transformer,
)
from piu_annotate.transformer.dataset import (
    NormalizationStats,
    chartstruct_to_sequence,
    collate_sequences,
)
from piu_annotate.transformer.model import (
    LimbTransformer,
    LimbTransformerConfig,
    LimbTransformerOutput,
)


class _RecordingReasoner:
    def __init__(self, calls):
        self.calls = calls
        self.initial = np.array([-1, 0], dtype=np.int64)
        self.patterns = [object()]

    def propose_limbs(self):
        self.calls.append(("propose_limbs",))
        return self.initial.copy(), self.patterns


class _RecordingFeaturizer:
    def __init__(self):
        self.pred_coords = [object(), object()]
        self.evaluations = []

    def evaluate(self, labels, verbose=False):
        self.evaluations.append((np.asarray(labels).copy(), verbose))


class _RecordingChart:
    def get_chart_level(self):
        return 10


class _RecordingTactician:
    def __init__(self, calls):
        self.calls = calls
        self.enforce_calls = 0

    @staticmethod
    def _labels(value):
        return np.full(2, value, dtype=np.int64)

    def initial_predict(self, labels, patterns):
        self.calls.append(
            ("initial_predict", np.asarray(labels).tolist(), patterns)
        )
        return self._labels(1)

    def score(self, labels):
        snapshot = np.asarray(labels).tolist()
        self.calls.append(("score", snapshot))
        return float(snapshot[0])

    def enforce_arrow_after_hold_release(self, labels):
        self.enforce_calls += 1
        self.calls.append(
            ("enforce_arrow_after_hold_release", np.asarray(labels).tolist())
        )
        return self._labels(2 if self.enforce_calls == 1 else 7)

    def flip_labels_by_score(self, labels):
        self.calls.append(("flip_labels_by_score", np.asarray(labels).tolist()))
        return self._labels(3)

    def flip_jack_sections(self, labels):
        self.calls.append(("flip_jack_sections", np.asarray(labels).tolist()))
        return self._labels(4)

    def beam_search(self, labels, width, n_iter):
        self.calls.append(
            ("beam_search", np.asarray(labels).tolist(), width, n_iter)
        )
        return self._labels(5)

    def fix_double_doublestep(self, labels):
        self.calls.append(("fix_double_doublestep", np.asarray(labels).tolist()))
        return self._labels(6)

    def detect_impossible_multihit(self, labels):
        self.calls.append(
            ("detect_impossible_multihit", np.asarray(labels).tolist())
        )
        return self._labels(8)

    def detect_impossible_lines_with_holds(self, labels):
        self.calls.append(
            ("detect_impossible_lines_with_holds", np.asarray(labels).tolist())
        )
        return self._labels(9)

    def remove_unforced_brackets(self, labels):
        self.calls.append(("remove_unforced_brackets", np.asarray(labels).tolist()))
        return self._labels(10)


def test_run_prediction_pipeline_preserves_exact_legacy_stage_order_and_candidates():
    calls = []
    cs = _RecordingChart()
    fcs = _RecordingFeaturizer()
    reasoner = _RecordingReasoner(calls)
    tactics = _RecordingTactician(calls)

    returned_cs, returned_fcs, labels = run_prediction_pipeline(
        cs, fcs, reasoner, tactics
    )

    assert returned_cs is cs
    assert returned_fcs is fcs
    np.testing.assert_array_equal(labels, np.array([10, 10]))
    assert fcs.evaluations == []
    assert calls == [
        ("propose_limbs",),
        ("initial_predict", [-1, 0], reasoner.patterns),
        ("score", [1, 1]),
        ("enforce_arrow_after_hold_release", [1, 1]),
        ("score", [2, 2]),
        ("flip_labels_by_score", [2, 2]),
        ("score", [3, 3]),
        ("flip_jack_sections", [3, 3]),
        ("score", [4, 4]),
        ("beam_search", [4, 4], 5, 3),
        ("score", [5, 5]),
        ("fix_double_doublestep", [5, 5]),
        ("score", [6, 6]),
        ("enforce_arrow_after_hold_release", [6, 6]),
        ("score", [7, 7]),
        ("detect_impossible_multihit", [7, 7]),
        ("detect_impossible_lines_with_holds", [8, 8]),
        ("remove_unforced_brackets", [9, 9]),
    ]


def test_run_prediction_pipeline_preserves_verbose_score_and_evaluation_calls():
    calls = []
    cs = _RecordingChart()
    fcs = _RecordingFeaturizer()
    reasoner = _RecordingReasoner(calls)
    tactics = _RecordingTactician(calls)

    run_prediction_pipeline(cs, fcs, reasoner, tactics, verbose=True)

    assert [call[0] for call in calls].count("score") == 17
    assert [labels.tolist() for labels, verbose in fcs.evaluations] == [
        [value, value] for value in range(1, 11)
    ]
    assert all(verbose is True for _, verbose in fcs.evaluations)


def test_predict_constructs_legacy_components_and_only_delegates(monkeypatch):
    cs = object()
    model_suite = object()
    fcs = object()
    reasoner = object()
    tactics = object()
    calls = []
    expected = object()

    monkeypatch.setattr(
        predictor_module.featurizers,
        "ChartStructFeaturizer",
        lambda actual_cs: calls.append(("featurizer", actual_cs)) or fcs,
    )
    monkeypatch.setattr(
        predictor_module,
        "PatternReasoner",
        lambda actual_cs, verbose=False: calls.append(
            ("reasoner", actual_cs, verbose)
        )
        or reasoner,
    )
    monkeypatch.setattr(
        predictor_module,
        "Tactician",
        lambda actual_cs, actual_fcs, actual_models, verbose=False: calls.append(
            ("tactician", actual_cs, actual_fcs, actual_models, verbose)
        )
        or tactics,
    )

    def delegate(actual_cs, actual_fcs, actual_reasoner, actual_tactics, verbose=False):
        calls.append(
            (
                "pipeline",
                actual_cs,
                actual_fcs,
                actual_reasoner,
                actual_tactics,
                verbose,
            )
        )
        return expected

    monkeypatch.setattr(predictor_module, "run_prediction_pipeline", delegate)

    assert predictor_module.predict(cs, model_suite, verbose=True) is expected
    assert calls == [
        ("featurizer", cs),
        ("reasoner", cs, True),
        ("tactician", cs, fcs, model_suite, True),
        ("pipeline", cs, fcs, reasoner, tactics, True),
    ]


def test_legacy_real_model_prediction_is_stable_after_pipeline_extraction():
    repository = Path(__file__).resolve().parents[2]
    chart_path = (
        repository
        / "artifacts/manual-chartstructs/120524"
        / "Queencard_-_(G)I-DLE_S3_ARCADE.csv"
    )
    model_root = repository / "artifacts/models/120524"
    model_paths = {
        "model_arrows_to_limb": model_root / "singles-arrows_to_limb.txt",
        "model_arrowlimbs_to_limb": model_root
        / "singles-arrowlimbs_to_limb.txt",
        "model_arrows_to_matchnext": model_root
        / "singles-arrows_to_matchnext.txt",
        "model_arrows_to_matchprev": model_root
        / "singles-arrows_to_matchprev.txt",
    }
    missing = [path for path in (chart_path, *model_paths.values()) if not path.is_file()]
    if missing:
        pytest.skip(
            "legacy characterization requires the checked-in Queencard chart "
            "and all four artifacts/models/120524 singles LightGBM files; missing: "
            + ", ".join(str(path.relative_to(repository)) for path in missing)
        )

    suite = SimpleNamespace(
        **{name: LGBModel.load(str(path)) for name, path in model_paths.items()}
    )
    cs = ChartStruct.from_file(str(chart_path))

    returned_cs, fcs, labels = predict(cs, suite)

    assert returned_cs is cs
    assert fcs.pred_coords == cs.get_prediction_coordinates()
    assert labels.dtype == np.int64
    assert labels.shape == (124,)
    assert "".join("lr"[label] for label in labels) == (
        "rlrrllrlrllrrlrrrllllrlrrrlrlllrlrlrlrllrlrlrlrlrlrlrllrllrrlrllll"
        "rlrrllrlrllrrlrlrlrllrlrlrlrlrlrrrllrrllrrllrlrrllrrlrlrlr"
    )


def _write_linear_chart(tmp_path, length, *, mode="singles", level=16):
    panel_count = 5 if mode == "singles" else 10
    lines = []
    for index in range(length):
        panel = index % panel_count
        lines.append("`" + "0" * panel + "1" + "0" * (panel_count - panel - 1))
    path = tmp_path / f"{mode}-{length}.csv"
    pd.DataFrame(
        {
            "Time": np.arange(length, dtype=float),
            "Beat": np.arange(length, dtype=float),
            "Line": lines,
            "Line with active holds": lines,
            "Limb annotation": ["?"] * length,
            "Metadata": [
                json.dumps({"TITLE": "Tiny", "ARTIST": "Test", "METER": str(level)})
            ]
            + [""] * (length - 1),
        }
    ).to_csv(path, index=False)
    return path


def _normalization():
    return NormalizationStats((0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0))


def _batch_and_components(path):
    cs = ChartStruct.from_file(str(path))
    sequence = chartstruct_to_sequence("adapter-test", cs)
    batch = collate_sequences([sequence], _normalization())
    fcs = ChartStructFeaturizer(cs)
    return cs, fcs, batch


class _FixedHeadModel:
    def __init__(self, direct_logits, teacher_logits, transition_logits, mode="singles"):
        self.config = SimpleNamespace(mode=mode)
        self.direct_logits = torch.tensor(direct_logits, dtype=torch.float32).unsqueeze(0)
        self.teacher_logits = torch.tensor(teacher_logits, dtype=torch.float32).unsqueeze(0)
        self.transition_logits = torch.tensor(
            transition_logits, dtype=torch.float32
        ).reshape(1, -1, 2)
        self.encode_calls = 0
        self.head_calls = 0
        self.teacher_contexts = []

    def encode_chart(self, batch):
        self.encode_calls += 1
        length = batch["padding_mask"].shape[1]
        return torch.zeros((1, length, 4), dtype=torch.float32)

    def heads_from_hidden(self, hidden, label_context, padding_mask):
        self.head_calls += 1
        return LimbTransformerOutput(
            teacher_logits=self.teacher_logits,
            direct_logits=self.direct_logits,
            transition_logits=self.transition_logits,
        )

    def teacher_logits_from_hidden(self, hidden, label_context, padding_mask):
        self.teacher_contexts.append(label_context.detach().cpu().clone())
        return self.teacher_logits


class _GenericSplitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(mode="singles")
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.encode_calls = 0

    def encode_chart(self, batch):
        self.encode_calls += 1
        raise AssertionError("generic model encoder must not run")

    def heads_from_hidden(self, hidden, label_context, padding_mask):
        raise AssertionError("generic model heads must not run")

    def teacher_logits_from_hidden(self, hidden, label_context, padding_mask):
        raise AssertionError("generic model teacher head must not run")


def test_transformer_tactician_matches_legacy_prediction_and_log_probability_contracts(
    tmp_path,
):
    cs, fcs, batch = _batch_and_components(_write_linear_chart(tmp_path, 2))
    model = _FixedHeadModel(
        direct_logits=[[2.0, 0.0], [0.0, 2.0]],
        teacher_logits=[[-1.0, 3.0], [5.0, -2.0]],
        transition_logits=[[-2.0, 2.0]],
    )
    tactics = TransformerTactician(cs, fcs, model, batch)

    assert tactics.predict_arrow().dtype == np.int64
    np.testing.assert_array_equal(tactics.predict_arrow(), [0, 1])
    direct_probability = np.array(
        [
            [np.exp(2) / (np.exp(2) + 1), 1 / (np.exp(2) + 1)],
            [1 / (np.exp(2) + 1), np.exp(2) / (np.exp(2) + 1)],
        ]
    )
    np.testing.assert_allclose(
        tactics.predict_arrow(logp=True), np.log(direct_probability), rtol=1e-6
    )

    candidate = np.array([0, -1], dtype=np.int64)
    before = candidate.copy()
    np.testing.assert_array_equal(tactics.predict_arrowlimbs(candidate), [1, 0])
    teacher_logp = tactics.predict_arrowlimbs("l?", logp=True)
    teacher_probability = np.array(
        [
            [1 / (1 + np.exp(4)), np.exp(4) / (1 + np.exp(4))],
            [np.exp(5) / (np.exp(5) + np.exp(-2)), np.exp(-2) / (np.exp(5) + np.exp(-2))],
        ]
    )
    np.testing.assert_allclose(teacher_logp, np.log(teacher_probability), rtol=1e-6)
    np.testing.assert_array_equal(candidate, before)
    assert model.teacher_contexts[0].tolist() == [[0, -1]]
    assert len(model.teacher_contexts) == 1

    np.testing.assert_array_equal(tactics.predict_matchnext(), [1, 0])
    np.testing.assert_array_equal(tactics.predict_matchprev(), [0, 1])
    next_logp = tactics.predict_matchnext(logp=True)
    prev_logp = tactics.predict_matchprev(logp=True)
    transition_probability = np.array(
        [1 / (1 + np.exp(4)), np.exp(4) / (1 + np.exp(4))]
    )
    np.testing.assert_allclose(next_logp[0], np.log(transition_probability), rtol=1e-6)
    np.testing.assert_allclose(prev_logp[1], np.log(transition_probability), rtol=1e-6)
    np.testing.assert_array_equal(next_logp[-1], [0.0, -np.inf])
    np.testing.assert_array_equal(prev_logp[0], [0.0, -np.inf])
    assert model.encode_calls == 1
    assert model.head_calls == 1
    np.testing.assert_allclose(tactics.initial_probabilities, direct_probability)


def test_all_unknown_context_reuses_initial_teacher_head_result(tmp_path):
    cs, fcs, batch = _batch_and_components(_write_linear_chart(tmp_path, 2))
    model = _FixedHeadModel(
        direct_logits=[[1.0, 0.0], [0.0, 1.0]],
        teacher_logits=[[0.0, 1.0], [1.0, 0.0]],
        transition_logits=[[1.0, 0.0]],
    )
    tactics = TransformerTactician(cs, fcs, model, batch)

    np.testing.assert_array_equal(tactics.predict_arrowlimbs("??"), [1, 0])

    assert model.head_calls == 1
    assert model.teacher_contexts == []


def test_transformer_tactician_handles_single_token_boundaries(tmp_path):
    cs, fcs, batch = _batch_and_components(_write_linear_chart(tmp_path, 1))
    model = _FixedHeadModel(
        direct_logits=[[0.0, 1.0]],
        teacher_logits=[[1.0, 0.0]],
        transition_logits=[],
    )
    tactics = TransformerTactician(cs, fcs, model, batch)

    np.testing.assert_array_equal(tactics.predict_matchnext(), [0])
    np.testing.assert_array_equal(tactics.predict_matchprev(), [0])
    np.testing.assert_array_equal(
        tactics.predict_matchnext(logp=True), [[0.0, -np.inf]]
    )
    np.testing.assert_array_equal(
        tactics.predict_matchprev(logp=True), [[0.0, -np.inf]]
    )


@pytest.mark.parametrize(
    "candidate,message",
    [
        ("l", "length"),
        ("lx", r"l, r, or \?"),
        (np.array([[0, 1]]), "one-dimensional"),
        (np.array([0.5, 1.0]), "integer"),
        (np.array([0, 2]), "-1, 0, or 1"),
    ],
)
def test_transformer_tactician_rejects_invalid_candidate_context(
    tmp_path, candidate, message
):
    cs, fcs, batch = _batch_and_components(_write_linear_chart(tmp_path, 2))
    model = _FixedHeadModel(
        direct_logits=[[1.0, 0.0], [0.0, 1.0]],
        teacher_logits=[[1.0, 0.0], [0.0, 1.0]],
        transition_logits=[[1.0, 0.0]],
    )
    tactics = TransformerTactician(cs, fcs, model, batch)

    with pytest.raises((TypeError, ValueError), match=message):
        tactics.predict_arrowlimbs(candidate)


def test_candidate_context_changes_other_positions_but_not_its_own(tmp_path):
    torch.manual_seed(17)
    cs, fcs, batch = _batch_and_components(_write_linear_chart(tmp_path, 3))
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0
        )
    ).eval()
    tactics = TransformerTactician(cs, fcs, model, batch)

    left = tactics.predict_arrowlimbs(np.array([0, 0, 0]), logp=True)
    right = tactics.predict_arrowlimbs(np.array([0, 1, 0]), logp=True)

    np.testing.assert_array_equal(left[1], right[1])
    assert not np.allclose(left[0], right[0])


@pytest.mark.parametrize("mode", ["singles", "doubles"])
@pytest.mark.parametrize("training", [False, True])
def test_predict_with_transformer_runs_cpu_pipeline_once_and_restores_model_state(
    tmp_path, training, mode
):
    path = _write_linear_chart(tmp_path, 6, mode=mode)
    cs = ChartStruct.from_file(str(path))
    annotations_before = cs.df["Limb annotation"].copy()
    torch.manual_seed(23)
    model = LimbTransformer(
        LimbTransformerConfig(
            mode, d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0.2
        )
    )
    model.train(training)
    model.label_context.train(not training)
    label_context_training = model.label_context.training
    encoder_calls = []
    direct_head_calls = []
    transition_head_calls = []
    handle = model.chart_encoder.register_forward_hook(
        lambda module, inputs, output: encoder_calls.append(1)
    )
    direct_handle = model.direct_head.register_forward_hook(
        lambda module, inputs, output: direct_head_calls.append(1)
    )
    transition_handle = model.transition_head.register_forward_hook(
        lambda module, inputs, output: transition_head_calls.append(1)
    )

    try:
        returned_cs, fcs, labels = predict_with_transformer(
            cs, model, _normalization()
        )
    finally:
        handle.remove()
        direct_handle.remove()
        transition_handle.remove()

    assert returned_cs is cs
    assert fcs.pred_coords == cs.get_prediction_coordinates()
    assert labels.shape == (6,)
    assert labels.dtype == np.int64
    assert model.training is training
    assert model.label_context.training is label_context_training
    assert encoder_calls == [1]
    assert direct_head_calls == [1]
    assert transition_head_calls == [1]
    assert all(parameter.grad is None for parameter in model.parameters())
    pd.testing.assert_series_equal(cs.df["Limb annotation"], annotations_before)


def test_predict_with_transformer_rejects_chart_model_mode_mismatch_without_state_change(
    tmp_path,
):
    cs = ChartStruct.from_file(str(_write_linear_chart(tmp_path, 6, mode="doubles")))
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0
        )
    ).train()

    with pytest.raises(ValueError, match="model mode.*singles.*chart mode.*doubles"):
        predict_with_transformer(cs, model, _normalization())

    assert model.training


def test_predict_with_transformer_rejects_generic_module_before_chart_extraction(
    tmp_path, monkeypatch
):
    cs = ChartStruct.from_file(str(_write_linear_chart(tmp_path, 6)))
    model = _GenericSplitModel()
    extraction_calls = []

    def unexpected_extraction(*args, **kwargs):
        extraction_calls.append((args, kwargs))
        raise AssertionError("chart extraction must not run")

    monkeypatch.setattr(
        adapter_module, "chartstruct_to_sequence", unexpected_extraction
    )

    with pytest.raises(TypeError, match="model must be a LimbTransformer"):
        predict_with_transformer(cs, model, _normalization())

    assert extraction_calls == []
    assert model.encode_calls == 0


@pytest.mark.parametrize(
    "normalization",
    [
        None,
        {"mean": [0.0] * 4, "std": [1.0] * 4},
        object(),
    ],
)
def test_predict_with_transformer_rejects_invalid_normalization_type_before_work(
    tmp_path, monkeypatch, normalization
):
    cs = ChartStruct.from_file(str(_write_linear_chart(tmp_path, 6)))
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0
        )
    )
    extraction_calls = []
    encoder_calls = []
    handle = model.chart_encoder.register_forward_hook(
        lambda module, inputs, output: encoder_calls.append(1)
    )

    def unexpected_extraction(*args, **kwargs):
        extraction_calls.append((args, kwargs))
        raise AssertionError("chart extraction must not run")

    monkeypatch.setattr(
        adapter_module, "chartstruct_to_sequence", unexpected_extraction
    )

    try:
        with pytest.raises(
            TypeError, match="normalization must be a NormalizationStats"
        ):
            predict_with_transformer(cs, model, normalization)
    finally:
        handle.remove()

    assert extraction_calls == []
    assert encoder_calls == []


def test_predict_with_transformer_retains_collation_validation_for_typed_stats(
    tmp_path,
):
    cs = ChartStruct.from_file(str(_write_linear_chart(tmp_path, 6)))
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0
        )
    )
    encoder_calls = []
    handle = model.chart_encoder.register_forward_hook(
        lambda module, inputs, output: encoder_calls.append(1)
    )

    try:
        with pytest.raises(
            ValueError, match="normalization statistics must be finite positive"
        ):
            predict_with_transformer(
                cs, model, NormalizationStats((0.0,), (1.0,))
            )
    finally:
        handle.remove()

    assert encoder_calls == []


def test_predict_with_transformer_rejects_short_chart_before_legacy_beam_search(
    tmp_path,
):
    cs = ChartStruct.from_file(str(_write_linear_chart(tmp_path, 1)))
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0
        )
    ).train()
    encoder_calls = []
    handle = model.chart_encoder.register_forward_hook(
        lambda module, inputs, output: encoder_calls.append(1)
    )

    try:
        with pytest.raises(
            ValueError,
            match="legacy prediction pipeline requires at least 5.*got 1",
        ):
            predict_with_transformer(cs, model, _normalization())
    finally:
        handle.remove()

    assert encoder_calls == []
    assert model.training


@pytest.mark.cuda
def test_predict_with_transformer_runs_cuda_bfloat16_pipeline(tmp_path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 adapter regression requires a supported CUDA GPU")
    cs = ChartStruct.from_file(str(_write_linear_chart(tmp_path, 6)))
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0
        )
    ).cuda().to(torch.bfloat16).train()

    _, _, labels = predict_with_transformer(cs, model, _normalization())

    assert labels.shape == (6,)
    assert labels.dtype == np.int64
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())
