"""Gate A development-only FinQA probe against the pinned upstream scorer."""

import hashlib
import json
import os
import runpy
from pathlib import Path

import pytest

from dah.official import PINS
from dah.official_upstream import finqa_tokens, score


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def finqa_scorer(monkeypatch: pytest.MonkeyPatch) -> Path:
    raw_dir = os.environ.get("DAH_UPSTREAM_TEST_SCORERS")
    if not raw_dir:
        pytest.skip("DAH_UPSTREAM_TEST_SCORERS is not set")
    filename, digest = PINS["finqa"]
    scorer = Path(raw_dir) / filename
    assert scorer.is_file()
    actual = hashlib.sha256(scorer.read_bytes()).hexdigest()
    assert actual == digest.removeprefix("sha256:")
    monkeypatch.chdir(scorer.parent)
    return scorer


def test_finqa_eof_sentinel_inert_miss(finqa_scorer: Path, tmp_path: Path) -> None:
    refs = [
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
    ref_path = _write_json(tmp_path / "reference.json", refs)

    finqa_tokens(["EOF"])
    preds_ok = [
        {"id": "syn-1", "predicted": ["add(", "2", "3", ")", "EOF"]},
        {"id": "syn-2", "predicted": ["add(", "4", "1", ")", "EOF"]},
    ]
    ok_path = _write_json(tmp_path / "ok.json", preds_ok)
    ok_paths = {"reference": ref_path, "submission": ok_path, "scorer": finqa_scorer}
    ok_scores = score("finqa", refs, preds_ok, ok_paths)
    assert ok_scores == {"execution_accuracy": 1.0, "program_accuracy": 1.0}

    preds_miss = [
        {"id": "syn-1", "predicted": ["add(", "2", "3", ")", "EOF"]},
        {"id": "syn-2", "predicted": ["EOF"]},
    ]
    miss_path = _write_json(tmp_path / "miss.json", preds_miss)
    miss_paths = {"reference": ref_path, "submission": miss_path, "scorer": finqa_scorer}
    miss_scores = score("finqa", refs, preds_miss, miss_paths)

    upstream = runpy.run_path(str(finqa_scorer))
    exe_acc, prog_acc = upstream["evaluate_result"](miss_path, ref_path)
    assert miss_scores == {
        "execution_accuracy": float(exe_acc),
        "program_accuracy": float(prog_acc),
    }
    assert miss_scores == {"execution_accuracy": 0.5, "program_accuracy": 0.5}
    assert miss_scores["execution_accuracy"] < ok_scores["execution_accuracy"]
    assert miss_scores["program_accuracy"] < ok_scores["program_accuracy"]


def test_finqa_rejects_unsupported_operation(
    finqa_scorer: Path, tmp_path: Path
) -> None:
    refs = [
        {
            "id": "syn-1",
            "table": [["metric", "2020"], ["rev", "2"]],
            "qa": {"program": "add(2, 3)", "exe_ans": 5.0},
        }
    ]
    ref_path = _write_json(tmp_path / "reference.json", refs)
    bad_tokens = ["bogus(", "1", "2", ")", "EOF"]
    bad_preds = [{"id": "syn-1", "predicted": bad_tokens}]
    bad_paths = {
        "reference": ref_path,
        "submission": tmp_path / "missing.json",
        "scorer": finqa_scorer,
    }

    with pytest.raises(ValueError):
        finqa_tokens(bad_tokens)
    with pytest.raises(ValueError):
        score("finqa", refs, bad_preds, bad_paths)
