import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest

import dah.official
from dah.official import OfficialConfig
from scripts import housing_measurement
from scripts.housing_measurement import measure

TRACK = "learned-hands-housing"


def _write_tsv(path: Path, rows: list[tuple[str, str, str]]) -> str:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_scorer(path: Path, content: bytes = b"def score(ref, sub): return {}\n") -> tuple[bytes, str]:
    path.write_bytes(content)
    return content, hashlib.sha256(content).hexdigest()


def _patch_pin_and_evaluate(
    monkeypatch: pytest.MonkeyPatch,
    pin: tuple[str, str],
    fake_eval: Callable[[OfficialConfig, Path], tuple[dict[str, str], dict[str, float]]],
) -> None:
    monkeypatch.setitem(dah.official.PINS, TRACK, pin)
    module_pins = getattr(housing_measurement, "PINS", None)
    if module_pins is not None and module_pins is not dah.official.PINS:
        monkeypatch.setitem(module_pins, TRACK, pin)
    monkeypatch.setattr(housing_measurement, "evaluate", fake_eval)


def test_measure_stages_raw_outputs_and_reports_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cases = [
        ("case-1", "Tenant received a 3-day pay or quit notice.", "Yes"),
        ("case-2", "Tenant asked about renewing a parking permit.", "No"),
        ("case-3", "Landlord locked tenant out without a court order.", "Yes"),
        ("case-4", "Lease specifies guest parking hours on weekends.", "No"),
    ]
    train_path = tmp_path / "train.tsv"
    train_sha = _write_tsv(train_path, [("index", "text", "answer"), *cases])

    scorer_path = tmp_path / "local_scorer.py"
    scorer_bytes, scorer_sha = _write_scorer(scorer_path)
    pinned_name = "learned_hands_housing_scorer.py"

    staged_checks: list[dict[str, object]] = []
    expected_ref = {case_id: gold for case_id, _, gold in cases}
    expected_sub = {
        "case-1": "  Yes \n",
        "case-2": "Unclear from narrative alone",
        "case-3": " \t ",
        "case-4": "",
    }
    expected_native = {"accuracy": 0.5, "f1": 0.25}

    def fake_evaluate(cfg: OfficialConfig, root: Path) -> tuple[dict[str, str], dict[str, float]]:
        root_path = Path(root)
        assert (cfg.track, cfg.cohort, cfg.submission) == (TRACK, "dev", "probe")
        staged_scorer = root_path / "scorers" / pinned_name
        assert staged_scorer.is_file()
        assert staged_scorer.read_bytes() == scorer_bytes

        json_files = [
            path
            for path in root_path.rglob("*.json")
            if "scorers" not in path.relative_to(root_path).parts
        ]
        assert len(json_files) == 2
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in json_files]
        for payload in payloads:
            assert isinstance(payload, dict)
            assert all(isinstance(k, str) and isinstance(v, str) for k, v in payload.items())
        assert expected_ref in payloads
        assert expected_sub in payloads
        staged_checks.append({"count": len(payloads)})
        return {"scorer": scorer_sha}, dict(expected_native)

    _patch_pin_and_evaluate(monkeypatch, (pinned_name, scorer_sha), fake_evaluate)

    seen_narratives: list[str] = []
    scripted_outputs: list[str | Exception] = [
        "  Yes \n",
        "Unclear from narrative alone",
        " \t ",
        TimeoutError("callback timed out"),
    ]

    def fake_answer(narrative: str) -> str:
        idx = len(seen_narratives)
        seen_narratives.append(narrative)
        outcome = scripted_outputs[idx]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    report = measure(train_path, train_sha, scorer_path, fake_answer)

    assert len(staged_checks) == 1
    assert seen_narratives == [text for _, text, _ in cases]
    assert set(report.keys()) == {"purpose", "cases", "blank", "timeout", "non_label", "native"}
    assert report["purpose"] == "housing_development_measurement_only"
    assert report["cases"] == 4
    assert report["blank"] == 1
    assert report["timeout"] == 1
    assert report["non_label"] == 1
    assert report["native"] == expected_native

    serialized = json.dumps(report)
    for forbidden in [
        *expected_ref.keys(),
        *expected_ref.values(),
        *expected_sub.values(),
        *seen_narratives,
    ]:
        if forbidden.strip():
            assert forbidden not in serialized

    assert set(tmp_path.iterdir()) == {train_path, scorer_path}


@pytest.mark.parametrize("tamper_target", ["train", "scorer"])
def test_measure_rejects_tampered_digest_before_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper_target: str
) -> None:
    train_path = tmp_path / "train.tsv"
    train_sha = _write_tsv(
        train_path,
        [
            ("index", "text", "answer"),
            ("c1", "Eviction notice posted on door.", "Yes"),
            ("c2", "Routine lease renewal question.", "No"),
        ],
    )
    scorer_path = tmp_path / "scorer.py"
    _, scorer_sha = _write_scorer(scorer_path)

    if tamper_target == "train":
        train_sha = "0" * 64
    else:
        scorer_sha = "f" * 64

    callback_calls: list[str] = []
    eval_calls: list[object] = []

    def fake_evaluate(cfg: OfficialConfig, root: Path) -> tuple[dict[str, str], dict[str, float]]:
        eval_calls.append((cfg, root))
        return {}, {}

    _patch_pin_and_evaluate(monkeypatch, ("scorer.py", scorer_sha), fake_evaluate)

    def record_answer(text: str) -> str:
        callback_calls.append(text)
        return "Yes"

    with pytest.raises((ValueError, RuntimeError)):
        measure(train_path, train_sha, scorer_path, record_answer)

    assert callback_calls == []
    assert eval_calls == []


@pytest.mark.parametrize(
    "rows",
    [
        [("id", "text", "answer"), ("c1", "Eviction notice.", "Yes"), ("c2", "Sink repair.", "No")],
        [("index", "text", "answer"), ("c1", "Eviction notice.", "Yes"), ("c1", "Sink repair.", "No")],
        [("index", "text", "answer"), ("", "Eviction notice.", "Yes"), ("c2", "Sink repair.", "No")],
        [("index", "text", "answer"), ("c1", "", "Yes"), ("c2", "Sink repair.", "No")],
        [("index", "text", "answer"), ("c1", "Eviction notice.", "Yes"), ("c2", "Lockout threat.", "Yes")],
    ],
)
def test_measure_rejects_invalid_tsv_before_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[tuple[str, str, str]]
) -> None:
    train_path = tmp_path / "train.tsv"
    train_sha = _write_tsv(train_path, rows)
    scorer_path = tmp_path / "scorer.py"
    _, scorer_sha = _write_scorer(scorer_path)

    callback_calls: list[str] = []
    eval_calls: list[object] = []

    def fake_evaluate(cfg: OfficialConfig, root: Path) -> tuple[dict[str, str], dict[str, float]]:
        eval_calls.append((cfg, root))
        return {}, {}

    _patch_pin_and_evaluate(monkeypatch, ("scorer.py", scorer_sha), fake_evaluate)

    def record_answer(text: str) -> str:
        callback_calls.append(text)
        return "Yes"

    with pytest.raises((ValueError, RuntimeError)):
        measure(train_path, train_sha, scorer_path, record_answer)

    assert callback_calls == []
    assert eval_calls == []


def test_measure_propagates_unrelated_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_path = tmp_path / "train.tsv"
    train_sha = _write_tsv(
        train_path,
        [
            ("index", "text", "answer"),
            ("c1", "Tenant threatened with eviction.", "Yes"),
            ("c2", "Question about pet deposit.", "No"),
        ],
    )
    scorer_path = tmp_path / "scorer.py"
    _, scorer_sha = _write_scorer(scorer_path)

    eval_calls: list[object] = []

    def fake_evaluate(cfg: OfficialConfig, root: Path) -> tuple[dict[str, str], dict[str, float]]:
        eval_calls.append((cfg, root))
        return {}, {}

    _patch_pin_and_evaluate(monkeypatch, ("scorer.py", scorer_sha), fake_evaluate)

    def failing_answer(_: str) -> str:
        raise RuntimeError("unexpected client failure")

    with pytest.raises(RuntimeError, match="unexpected client failure"):
        measure(train_path, train_sha, scorer_path, failing_answer)

    assert eval_calls == []
