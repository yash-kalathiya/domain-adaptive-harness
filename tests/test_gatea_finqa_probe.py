"""Gate A development-only FinQA probe against the pinned upstream scorer."""

from pathlib import Path
from typing import Literal

import pytest
from official_scorer_fixtures import evaluate_submission, stage_official_root, write_json

from dah.official import OfficialConfig, evaluate

TRACK: Literal["finqa"] = "finqa"
REFS: list[dict[str, object]] = [
    {
        "id": "syn-1",
        "table": [["metric", "2020"], ["rev", "2"]],
        "qa": {"program": "add(2, 3)", "exe_ans": 5.0},
    },
    {
        "id": "syn-2",
        "table": [["metric", "2020"], ["rev", "4"]],
        "qa": {"program": "add(4, 1)", "exe_ans": 5.0},
    },
]


@pytest.fixture
def finqa_root(tmp_path: Path) -> Path:
    """Stage pinned FinQA scorer files and synthetic FinQA references."""
    return stage_official_root(tmp_path, TRACK, REFS)


def test_finqa_eof_sentinel_inert_miss(finqa_root: Path) -> None:
    """Verify bare EOF sentinel is accepted as an inert miss while valid programs score 1.0."""
    ok_metrics = evaluate_submission(
        finqa_root,
        TRACK,
        "ok",
        [
            {"id": "syn-1", "predicted": ["add(", "2", "3", ")", "EOF"]},
            {"id": "syn-2", "predicted": ["add(", "4", "1", ")", "EOF"]},
        ],
    )
    assert ok_metrics == {"execution_accuracy": 1.0, "program_accuracy": 1.0}

    miss_metrics = evaluate_submission(
        finqa_root,
        TRACK,
        "miss",
        [
            {"id": "syn-1", "predicted": ["add(", "2", "3", ")", "EOF"]},
            {"id": "syn-2", "predicted": ["EOF"]},
        ],
    )
    assert miss_metrics == {"execution_accuracy": 0.5, "program_accuracy": 0.5}


def test_finqa_rejects_unsupported_operation(finqa_root: Path) -> None:
    """Verify unsupported FinQA operations fail validation before scoring."""
    write_json(
        finqa_root / "submissions" / TRACK / "bad.json",
        [
            {"id": "syn-1", "predicted": ["bogus(", "1", "2", ")", "EOF"]},
            {"id": "syn-2", "predicted": ["add(", "4", "1", ")", "EOF"]},
        ],
    )
    bad_cfg = OfficialConfig(track=TRACK, cohort="probe", submission="bad")
    with pytest.raises(ValueError, match=r"^Upstream scorer rejected the input$"):
        evaluate(bad_cfg, finqa_root)
