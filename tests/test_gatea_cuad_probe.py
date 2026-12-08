import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from dah.official import PINS, OfficialConfig, evaluate

Preds = dict[str, list[dict[str, Any]]]
SQUAD_REFS: dict[str, Any] = {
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
    raw_dir = os.environ.get("DAH_UPSTREAM_TEST_SCORERS")
    if not raw_dir:
        pytest.skip("DAH_UPSTREAM_TEST_SCORERS is not set")
    source = Path(raw_dir)
    scorers = tmp_path / "scorers"
    scorers.mkdir()
    filename, _ = PINS["cuad"]
    shutil.copyfile(source / filename, scorers / filename)
    shutil.copyfile(
        source / "category_descriptions.csv",
        scorers / "category_descriptions.csv",
    )
    ref_path = tmp_path / "references" / "cuad" / "probe.json"
    ref_path.parent.mkdir(parents=True)
    ref_path.write_text(json.dumps(SQUAD_REFS))
    (tmp_path / "submissions" / "cuad").mkdir(parents=True)
    return tmp_path


def _pair(pos_p: float, neg_p: float) -> Preds:
    return {
        "c1__pos": [{"text": "alpha beta", "probability": pos_p}],
        "c1__neg": [{"text": "gamma delta", "probability": neg_p}],
    }


def _score(root: Path, name: str, preds: Preds) -> dict[str, float]:
    sub_path = root / "submissions" / "cuad" / f"{name}.json"
    sub_path.write_text(json.dumps(preds))
    config = OfficialConfig(track="cuad", cohort="probe", submission=name)
    pins, metrics = evaluate(config, root)
    assert pins["scorer"] == PINS["cuad"][1]
    return metrics


def test_same_order_grid_tie_and_zero_threshold(cuad_root: Path) -> None:
    sep = _score(cuad_root, "sep", _pair(0.90, 0.50))
    tie = _score(cuad_root, "tie", _pair(0.505, 0.502))
    zero = _score(cuad_root, "zero", _pair(0.0005, 0.0))
    sub = _score(cuad_root, "sub", _pair(0.0005, 0.0002))
    assert sep["aupr"] == pytest.approx(1.0)
    assert tie["aupr"] == pytest.approx(0.5)
    assert sep["aupr"] != tie["aupr"]
    assert zero["aupr"] == pytest.approx(1.0)
    assert sub["aupr"] == pytest.approx(0.5)
    assert zero["aupr"] != sub["aupr"]


def test_empty_list_and_failure_indistinguishable(cuad_root: Path) -> None:
    pos: list[dict[str, Any]] = [{"text": "alpha beta", "probability": 0.90}]
    empty_neg: Preds = {"c1__pos": pos, "c1__neg": []}
    abstention: Preds = {
        "c1__pos": pos,
        "c1__neg": [{"text": "", "probability": 0.9}],
    }
    all_empty: Preds = {"c1__pos": [], "c1__neg": []}
    m_empty = _score(cuad_root, "empty_neg", empty_neg)
    m_abstain = _score(cuad_root, "abstention", abstention)
    m_failed = _score(cuad_root, "all_empty", all_empty)
    assert m_empty == m_abstain
    assert m_empty["aupr"] == pytest.approx(1.0)
    assert set(m_failed) == {"aupr", "prec_at_80_recall", "prec_at_90_recall"}
    assert all(val == pytest.approx(0.0) for val in m_failed.values())


def test_unpinned_scorer_rejected(cuad_root: Path) -> None:
    (cuad_root / "scorers" / PINS["cuad"][0]).write_text(
        'raise RuntimeError("Unpinned code must not run")'
    )
    with pytest.raises(ValueError, match="digest"):
        _score(cuad_root, "tampered", _pair(0.90, 0.50))
