import hashlib
import math
import os
import runpy
from pathlib import Path
from typing import Any

import pytest

from dah.official import PINS

CSV_SHA256 = "7499950ee04d2ed2841c0f8ec2ef96b91be039bc2ea3c4edcc36334a465b1f36"
Preds = dict[str, list[dict[str, Any]]]
SQUAD_REFS: dict[str, Any] = {
    "data": [{
        "paragraphs": [{
            "qas": [
                {"id": "c1__pos", "answers": [{"text": "alpha beta"}]},
                {"id": "c1__neg", "answers": []},
            ]
        }]
    }]
}


@pytest.fixture
def cuad_scorer(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    raw_dir = os.environ.get("DAH_UPSTREAM_TEST_SCORERS")
    if not raw_dir:
        pytest.skip("DAH_UPSTREAM_TEST_SCORERS is not set")
    scorer_dir = Path(raw_dir)
    filename, digest = PINS["cuad"]
    scorer_path = scorer_dir / filename
    csv_path = scorer_dir / "category_descriptions.csv"
    assert hashlib.sha256(scorer_path.read_bytes()).hexdigest() == digest
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == CSV_SHA256
    monkeypatch.chdir(scorer_dir)
    return runpy.run_path(str(scorer_path))


def _pair(pos_p: float, neg_p: float) -> Preds:
    return {
        "c1__pos": [{"text": "alpha beta", "probability": pos_p}],
        "c1__neg": [{"text": "gamma delta", "probability": neg_p}],
    }


def _score(
    scorer: dict[str, Any], preds: Preds
) -> tuple[list[float], list[float], list[float], float]:
    answers: dict[str, list[str]] = scorer["get_answers"](SQUAD_REFS)
    assert answers == {"c1__pos": ["alpha beta"], "c1__neg": []}
    prec, rec, confs = scorer["get_precisions_recalls"](preds, answers)
    return prec, rec, confs, float(scorer["get_aupr"](prec, rec))


def test_same_order_grid_tie_and_zero_threshold(cuad_scorer: dict[str, Any]) -> None:
    _, _, _, aupr_sep = _score(cuad_scorer, _pair(0.90, 0.50))
    _, _, _, aupr_tie = _score(cuad_scorer, _pair(0.505, 0.502))
    _, _, _, aupr_zero = _score(cuad_scorer, _pair(0.0005, 0.0))
    _, _, _, aupr_sub = _score(cuad_scorer, _pair(0.0005, 0.0002))
    assert aupr_sep == pytest.approx(1.0) and aupr_tie == pytest.approx(0.5)
    assert aupr_sep != aupr_tie
    assert aupr_zero == pytest.approx(1.0) and aupr_sub == pytest.approx(0.5)
    assert aupr_zero != aupr_sub


def test_empty_list_and_failure_indistinguishable(cuad_scorer: dict[str, Any]) -> None:
    pos: list[dict[str, Any]] = [{"text": "alpha beta", "probability": 0.90}]
    empty_neg: Preds = {"c1__pos": pos, "c1__neg": []}
    abstention: Preds = {"c1__pos": pos, "c1__neg": [{"text": "", "probability": 0.9}]}
    all_empty: Preds = {"c1__pos": [], "c1__neg": []}
    p1, r1, c1, aupr1 = _score(cuad_scorer, empty_neg)
    p2, r2, c2, aupr2 = _score(cuad_scorer, abstention)
    _, r0, _, aupr0 = _score(cuad_scorer, all_empty)
    assert r1 == r2 and c1 == c2
    assert all(
        (a == b) or (math.isnan(a) and math.isnan(b))
        for a, b in zip(p1, p2, strict=True)
    )
    assert aupr1 == aupr2 == pytest.approx(1.0)
    assert all(r == 0.0 for r in r0) and aupr0 == pytest.approx(0.0)
