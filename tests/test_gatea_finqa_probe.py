"""Gate A development-only FinQA probe against the pinned upstream scorer."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from dah.official import OfficialConfig, evaluate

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


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def finqa_root(tmp_path: Path) -> Path:
    raw_dir = os.environ.get("DAH_UPSTREAM_TEST_SCORERS")
    if not raw_dir:
        pytest.skip("DAH_UPSTREAM_TEST_SCORERS is not set")
    src = Path(raw_dir) / "finqa.py"
    assert src.is_file()
    scorer = tmp_path / "scorers" / "finqa.py"
    scorer.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, scorer)
    _write_json(tmp_path / "references/finqa/probe.json", REFS)
    return tmp_path


def test_finqa_eof_sentinel_inert_miss(finqa_root: Path) -> None:
    sub_dir = finqa_root / "submissions/finqa"
    scorer_bytes = (finqa_root / "scorers/finqa.py").read_bytes()
    expected_digest = hashlib.sha256(scorer_bytes).hexdigest()

    _write_json(
        sub_dir / "ok.json",
        [
            {"id": "syn-1", "predicted": ["add(", "2", "3", ")", "EOF"]},
            {"id": "syn-2", "predicted": ["add(", "4", "1", ")", "EOF"]},
        ],
    )
    ok_pins, ok_metrics = evaluate(
        OfficialConfig(track="finqa", cohort="probe", submission="ok"),
        finqa_root,
    )
    assert ok_pins["scorer"] == expected_digest
    assert ok_metrics == {"execution_accuracy": 1.0, "program_accuracy": 1.0}

    _write_json(
        sub_dir / "miss.json",
        [
            {"id": "syn-1", "predicted": ["add(", "2", "3", ")", "EOF"]},
            {"id": "syn-2", "predicted": ["EOF"]},
        ],
    )
    miss_pins, miss_metrics = evaluate(
        OfficialConfig(track="finqa", cohort="probe", submission="miss"),
        finqa_root,
    )
    assert miss_pins["scorer"] == expected_digest
    assert miss_metrics == {"execution_accuracy": 0.5, "program_accuracy": 0.5}


def test_finqa_rejects_unsupported_operation(finqa_root: Path) -> None:
    _write_json(
        finqa_root / "submissions/finqa/bad.json",
        [
            {"id": "syn-1", "predicted": ["bogus(", "1", "2", ")", "EOF"]},
            {"id": "syn-2", "predicted": ["add(", "4", "1", ")", "EOF"]},
        ],
    )
    bad_cfg = OfficialConfig(track="finqa", cohort="probe", submission="bad")
    with pytest.raises(ValueError, match=r"^Upstream scorer rejected the input$"):
        evaluate(bad_cfg, finqa_root)
