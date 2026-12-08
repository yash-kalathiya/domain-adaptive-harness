"""Gate A development-only Learned Hands Housing probe against the pinned upstream scorer."""

import re
from pathlib import Path
from typing import Literal

import pytest
from official_scorer_fixtures import evaluate_submission, stage_official_root, write_json

from dah.official import OfficialConfig, evaluate

TRACK: Literal["learned-hands-housing"] = "learned-hands-housing"
REFS: dict[str, str] = {"c1": "Yes", "c2": "Yes", "c3": "No", "c4": "No"}


def custom_policy(text: str) -> str:
    """Extract an unambiguous yes/no token from generated response text."""
    tokens = re.findall(r"[a-z]+", text.lower())
    if "yes" in tokens and "no" not in tokens:
        return "yes"
    if "no" in tokens and "yes" not in tokens:
        return "no"
    return ""


@pytest.fixture
def housing_root(tmp_path: Path) -> Path:
    """Stage pinned LegalBench scorer files and synthetic housing references."""
    return stage_official_root(tmp_path, TRACK, REFS)


@pytest.mark.parametrize(
    ("preds", "expected_native", "expected_custom"),
    [
        ({"c1": "yes", "c2": "YES", "c3": " no ", "c4": "No"}, 1.0, 1.0),
        ({"c1": "Yes.", "c2": "Yes!", "c3": "No,", "c4": '"No"'}, 1.0, 1.0),
        (
            {
                "c1": "Answer: Yes",
                "c2": "Yes, housing issue.",
                "c3": "Answer: No",
                "c4": "No, unrelated.",
            },
            0.0,
            1.0,
        ),
        ({"c1": "", "c2": "Yes", "c3": "   ", "c4": "No"}, 0.5, 0.5),
        ({"c1": "", "c2": "", "c3": "   ", "c4": ""}, 0.0, 0.0),
    ],
)
def test_gatea_housing_normalization_probe(
    housing_root: Path,
    preds: dict[str, str],
    expected_native: float,
    expected_custom: float,
) -> None:
    """Compare upstream normalization against explicit yes/no extraction on synthetic outputs."""
    custom_preds = {k: custom_policy(preds[k]) for k in REFS}
    assert len(custom_preds) == len(REFS)
    native_metrics = evaluate_submission(housing_root, TRACK, "native", preds)
    custom_metrics = evaluate_submission(housing_root, TRACK, "custom", custom_preds)
    native_score = native_metrics["balanced_accuracy"]
    custom_score = custom_metrics["balanced_accuracy"]
    assert native_score == pytest.approx(expected_native)
    assert custom_score == pytest.approx(expected_custom)
    if expected_native != expected_custom:
        assert native_score != custom_score


def test_gatea_housing_missing_scorer_fails(tmp_path: Path) -> None:
    """Verify evaluate() raises FileNotFoundError when the scorer artifact is missing."""
    write_json(tmp_path / "references" / TRACK / "probe.json", REFS)
    write_json(tmp_path / "submissions" / TRACK / "native.json", REFS)
    cfg = OfficialConfig(track=TRACK, cohort="probe", submission="native")
    with pytest.raises(FileNotFoundError):
        evaluate(cfg, tmp_path)
