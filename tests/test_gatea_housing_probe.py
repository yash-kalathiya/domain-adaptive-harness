import hashlib
import json
import os
import re
import runpy
from pathlib import Path
from typing import Any

import pytest

from dah.official import PINS

TRACK = "learned-hands-housing"
REFS = {"c1": "Yes", "c2": "Yes", "c3": "No", "c4": "No"}


def custom_policy(text: str) -> str:
    tokens = re.findall(r"[a-z]+", text.lower())
    if "yes" in tokens and "no" not in tokens:
        return "yes"
    if "no" in tokens and "yes" not in tokens:
        return "no"
    return ""


@pytest.fixture
def housing_scorer(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    root_env = os.environ.get("DAH_UPSTREAM_TEST_SCORERS")
    if not root_env:
        pytest.skip("DAH_UPSTREAM_TEST_SCORERS not set")
    root = Path(root_env)
    filename, digest = PINS[TRACK]
    scorer_path = root / filename
    if not scorer_path.is_file():
        pytest.skip(f"Missing upstream scorer: {scorer_path}")
    actual = hashlib.sha256(scorer_path.read_bytes()).hexdigest()
    assert actual == digest.removeprefix("sha256:")
    monkeypatch.chdir(root)
    return runpy.run_path(str(scorer_path))


@pytest.mark.filterwarnings(
    "ignore:y_pred contains classes not in y_true:UserWarning"
)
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
    housing_scorer: dict[str, Any],
    tmp_path: Path,
    preds: dict[str, str],
    expected_native: float,
    expected_custom: float,
) -> None:
    refs_path = tmp_path / "refs.json"
    preds_path = tmp_path / "preds.json"
    refs_path.write_text(json.dumps(REFS), encoding="utf-8")
    preds_path.write_text(json.dumps(preds), encoding="utf-8")
    loaded_refs = json.loads(refs_path.read_text(encoding="utf-8"))
    loaded_preds = json.loads(preds_path.read_text(encoding="utf-8"))

    ids = list(loaded_refs)
    answers = [loaded_refs[k] for k in ids]
    generations = [loaded_preds[k] for k in ids]

    normalize = housing_scorer["normalize"]
    evaluate = housing_scorer["evaluate"]
    native_norm = [normalize(g, stem=False) for g in generations]
    custom_norm = [custom_policy(g) for g in generations]
    assert len(native_norm) == len(answers)
    assert len(custom_norm) == len(answers)

    native_score = float(evaluate("learned_hands_housing", generations, answers))
    custom_score = float(evaluate("learned_hands_housing", custom_norm, answers))
    assert native_score == pytest.approx(expected_native)
    assert custom_score == pytest.approx(expected_custom)
    if expected_native != expected_custom:
        assert native_score != custom_score
