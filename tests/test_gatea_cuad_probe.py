"""Gate A development-only CUAD probe against the pinned upstream scorer."""

from pathlib import Path
from typing import Any, Literal

import pytest
from official_scorer_fixtures import evaluate_submission, stage_official_root

TRACK: Literal["cuad"] = "cuad"
CuadPredictions = dict[str, list[dict[str, Any]]]
SYNTHETIC_CUAD_REFS: dict[str, Any] = {
    "data": [
        {
            "paragraphs": [
                {
                    "qas": [
                        {"id": "c1__pos", "answers": [{"text": "alpha beta"}]},
                        {"id": "c1__neg", "answers": []},
                    ]
                }
            ]
        }
    ]
}


@pytest.fixture
def cuad_root(tmp_path: Path) -> Path:
    """Stage pinned CUAD scorer files and synthetic SQuAD-style references."""
    return stage_official_root(tmp_path, TRACK, SYNTHETIC_CUAD_REFS)


def _prediction_pair(positive_prob: float, negative_prob: float) -> CuadPredictions:
    return {
        "c1__pos": [{"text": "alpha beta", "probability": positive_prob}],
        "c1__neg": [{"text": "gamma delta", "probability": negative_prob}],
    }


def test_cuad_threshold_grid_tie_and_zero_floor(cuad_root: Path) -> None:
    """Verify CUAD threshold-grid rounding ties and zero-floor separation."""
    separated_metrics = evaluate_submission(
        cuad_root, TRACK, "separated", _prediction_pair(0.90, 0.50)
    )
    grid_tied_metrics = evaluate_submission(
        cuad_root, TRACK, "grid_tied", _prediction_pair(0.505, 0.502)
    )
    zero_negative_metrics = evaluate_submission(
        cuad_root, TRACK, "zero_negative", _prediction_pair(0.0005, 0.0)
    )
    subgrid_tied_metrics = evaluate_submission(
        cuad_root, TRACK, "subgrid_tied", _prediction_pair(0.0005, 0.0002)
    )
    assert separated_metrics["aupr"] == pytest.approx(1.0)
    assert grid_tied_metrics["aupr"] == pytest.approx(0.5)
    assert separated_metrics["aupr"] != grid_tied_metrics["aupr"]
    assert zero_negative_metrics["aupr"] == pytest.approx(1.0)
    assert subgrid_tied_metrics["aupr"] == pytest.approx(0.5)
    assert zero_negative_metrics["aupr"] != subgrid_tied_metrics["aupr"]


def test_cuad_empty_list_matches_abstention_and_all_empty_scores_zero(cuad_root: Path) -> None:
    """Verify empty negative lists match explicit abstention while all-empty scores zero."""
    positive_hit: list[dict[str, Any]] = [{"text": "alpha beta", "probability": 0.90}]
    empty_negative_list: CuadPredictions = {"c1__pos": positive_hit, "c1__neg": []}
    explicit_abstention: CuadPredictions = {
        "c1__pos": positive_hit,
        "c1__neg": [{"text": "", "probability": 0.9}],
    }
    all_empty_predictions: CuadPredictions = {"c1__pos": [], "c1__neg": []}

    empty_list_metrics = evaluate_submission(
        cuad_root, TRACK, "empty_negative_list", empty_negative_list
    )
    abstention_metrics = evaluate_submission(
        cuad_root, TRACK, "explicit_abstention", explicit_abstention
    )
    all_empty_metrics = evaluate_submission(
        cuad_root, TRACK, "all_empty_predictions", all_empty_predictions
    )

    assert empty_list_metrics == abstention_metrics
    assert empty_list_metrics["aupr"] == pytest.approx(1.0)
    assert set(all_empty_metrics) == {"aupr", "prec_at_80_recall", "prec_at_90_recall"}
    assert all(value == pytest.approx(0.0) for value in all_empty_metrics.values())
