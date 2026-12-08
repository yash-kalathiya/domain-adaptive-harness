import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Literal

import pytest

from dah.official import PINS, OfficialConfig, evaluate

TRACK: Literal["learned-hands-housing"] = "learned-hands-housing"
REFS: dict[str, str] = {"c1": "Yes", "c2": "Yes", "c3": "No", "c4": "No"}


def custom_policy(text: str) -> str:
    tokens = re.findall(r"[a-z]+", text.lower())
    if "yes" in tokens and "no" not in tokens:
        return "yes"
    if "no" in tokens and "yes" not in tokens:
        return "no"
    return ""


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def official_root(tmp_path: Path) -> Path:
    source = os.environ.get("DAH_UPSTREAM_TEST_SCORERS")
    if not source:
        pytest.skip("DAH_UPSTREAM_TEST_SCORERS not set")
    filename, digest = PINS[TRACK]
    src_scorer = Path(source) / filename
    if not src_scorer.is_file():
        pytest.fail(f"Missing configured upstream scorer: {src_scorer}")
    scorer = tmp_path / "scorers" / filename
    scorer.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_scorer, scorer)
    assert hashlib.sha256(scorer.read_bytes()).hexdigest() == digest
    _write_json(tmp_path / "references" / TRACK / "synthetic.json", REFS)
    return tmp_path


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
    official_root: Path,
    preds: dict[str, str],
    expected_native: float,
    expected_custom: float,
) -> None:
    _, digest = PINS[TRACK]
    custom_preds = {k: custom_policy(preds[k]) for k in REFS}
    assert len(custom_preds) == len(REFS)
    _write_json(official_root / "submissions" / TRACK / "native.json", preds)
    _write_json(official_root / "submissions" / TRACK / "custom.json", custom_preds)
    native_cfg = OfficialConfig(track=TRACK, cohort="synthetic", submission="native")
    custom_cfg = OfficialConfig(track=TRACK, cohort="synthetic", submission="custom")
    native_pins, native_metrics = evaluate(native_cfg, official_root)
    custom_pins, custom_metrics = evaluate(custom_cfg, official_root)
    assert native_pins["scorer"] == digest
    assert custom_pins["scorer"] == digest
    native_score = native_metrics["balanced_accuracy"]
    custom_score = custom_metrics["balanced_accuracy"]
    assert native_score == pytest.approx(expected_native)
    assert custom_score == pytest.approx(expected_custom)
    if expected_native != expected_custom:
        assert native_score != custom_score


def test_gatea_housing_missing_and_unpinned_scorer_fail(tmp_path: Path) -> None:
    _write_json(tmp_path / "references" / TRACK / "synthetic.json", REFS)
    _write_json(tmp_path / "submissions" / TRACK / "native.json", REFS)
    cfg = OfficialConfig(track=TRACK, cohort="synthetic", submission="native")
    with pytest.raises(FileNotFoundError):
        evaluate(cfg, tmp_path)
    scorer = tmp_path / "scorers" / PINS[TRACK][0]
    scorer.parent.mkdir(parents=True, exist_ok=True)
    scorer.write_text("raise RuntimeError('unpinned')", encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        evaluate(cfg, tmp_path)
