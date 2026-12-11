import httpx
import pytest

from scripts.justicebench_intake import (
    ArmResult,
    Prediction,
    Record,
    _score_arm,
    make_loopback_client,
    score_paired,
)


def _make_record(
    record_id: str,
    query: str = "Synthetic intake query without labels.",
    issue: str = "housing",
    state: str = "CA",
    emergency: str = "no",
) -> Record:
    return Record(
        record_id=record_id,
        query=query,
        issue=issue,
        state=state,
        emergency=emergency,
    )


def _make_result(
    prediction: Prediction | None,
    *,
    attempts: int = 1,
    latency_ms: float = 100.0,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    total_tokens: int | None = None,
) -> ArmResult:
    toks = (prompt_tokens + completion_tokens) if total_tokens is None else total_tokens
    return ArmResult(
        prediction=prediction,
        attempts=attempts,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=toks,
    )


def test_score_paired_metrics_and_deltas() -> None:
    records = [
        _make_record("r0", "Eviction notice received", "housing", "CA", "yes"),
        _make_record("r1", "Unpaid overtime wages", "employment", "NY", "no"),
        _make_record("r2", "SNAP benefits terminated", "benefits", "TX", "yes"),
        _make_record("r3", "Child custody question", "family", "FL", "no"),
    ]
    control = [
        _make_result(Prediction("housing", "CA", "yes"), attempts=1, latency_ms=100.0, prompt_tokens=10, completion_tokens=5),
        _make_result(Prediction("housing", "NY", "yes"), attempts=2, latency_ms=200.0, prompt_tokens=20, completion_tokens=10),
        _make_result(Prediction("benefits", "TX", "no"), attempts=1, latency_ms=150.0, prompt_tokens=15, completion_tokens=5),
        _make_result(Prediction("family", "OH", "no"), attempts=1, latency_ms=150.0, prompt_tokens=15, completion_tokens=10),
    ]
    treatment = [
        _make_result(Prediction("housing", "CA", "yes"), attempts=1, latency_ms=80.0, prompt_tokens=12, completion_tokens=6),
        _make_result(Prediction("employment", "NY", "no"), attempts=1, latency_ms=120.0, prompt_tokens=12, completion_tokens=6),
        _make_result(Prediction("benefits", "TX", "yes"), attempts=1, latency_ms=100.0, prompt_tokens=12, completion_tokens=6),
        _make_result(Prediction("family", "FL", "no"), attempts=1, latency_ms=100.0, prompt_tokens=14, completion_tokens=6),
    ]

    report = score_paired(records, control, treatment, positive_emergency="yes")

    assert report["n_total"] == 4
    assert isinstance(report["disclaimer"], str)

    ctrl = report["control"]
    assert ctrl["n_total"] == 4
    assert ctrl["missing_outputs"] == 0
    assert ctrl["valid_outputs"] == 4
    assert ctrl["issue_correct"] == 3
    assert ctrl["issue_accuracy"] == pytest.approx(0.75)
    assert ctrl["state_correct"] == 3
    assert ctrl["state_accuracy"] == pytest.approx(0.75)
    assert ctrl["emergency_correct"] == 2
    assert ctrl["emergency_accuracy"] == pytest.approx(0.5)
    assert ctrl["joint_correct"] == 1
    assert ctrl["joint_accuracy"] == pytest.approx(0.25)
    assert ctrl["emergency_misses"] == 1
    assert ctrl["emergency_false_alarms"] == 1
    assert ctrl["total_latency_ms"] == pytest.approx(600.0)
    assert ctrl["mean_latency_ms"] == pytest.approx(150.0)
    assert ctrl["total_prompt_tokens"] == 60
    assert ctrl["total_completion_tokens"] == 30
    assert ctrl["total_tokens"] == 90
    assert ctrl["mean_tokens"] == pytest.approx(22.5)
    assert ctrl["total_attempts"] == 5
    assert ctrl["retries"] == 1

    trt = report["treatment"]
    assert trt["joint_correct"] == 4
    assert trt["joint_accuracy"] == pytest.approx(1.0)
    assert trt["emergency_misses"] == 0
    assert trt["emergency_false_alarms"] == 0
    assert trt["mean_latency_ms"] == pytest.approx(100.0)
    assert trt["total_tokens"] == 74
    assert trt["retries"] == 0

    paired = report["paired"]
    assert paired["delta_missing_outputs"] == 0
    assert paired["delta_emergency_misses"] == -1
    assert paired["delta_emergency_false_alarms"] == -1
    assert paired["delta_mean_latency_ms"] == pytest.approx(-50.0)
    assert paired["delta_total_tokens"] == -16

    joint = paired["fields"]["joint"]
    assert joint["control_accuracy"] == pytest.approx(0.25)
    assert joint["treatment_accuracy"] == pytest.approx(1.0)
    assert joint["delta_accuracy"] == pytest.approx(0.75)
    assert joint["both_correct"] == 1
    assert joint["treatment_only_correct"] == 3
    assert joint["control_only_correct"] == 0
    assert joint["both_wrong"] == 0
    assert 0.0 <= joint["mcnemar_exact_p"] <= 1.0


def test_score_paired_mcnemar_ties_and_discordance() -> None:
    records = [_make_record(f"r{i}") for i in range(6)]
    wrong = _make_result(Prediction("employment", "NY", "yes"))
    right = _make_result(Prediction("housing", "CA", "no"))

    tied = score_paired(records, [right] * 6, [right] * 6, positive_emergency="yes")
    assert tied["paired"]["fields"]["joint"]["treatment_only_correct"] == 0
    assert tied["paired"]["fields"]["joint"]["control_only_correct"] == 0
    assert tied["paired"]["fields"]["joint"]["mcnemar_exact_p"] == pytest.approx(1.0)

    improved = score_paired(records, [wrong] * 6, [right] * 6, positive_emergency="yes")
    joint = improved["paired"]["fields"]["joint"]
    assert joint["treatment_only_correct"] == 6
    assert joint["control_only_correct"] == 0
    assert joint["mcnemar_exact_p"] == pytest.approx(2 * (0.5 ** 6))


def test_score_paired_rejects_empty_and_mismatched_sequences() -> None:
    rec = [_make_record("r0")]
    res = [_make_result(Prediction("housing", "CA", "no"))]

    with pytest.raises(ValueError):
        score_paired([], [], [], positive_emergency="yes")

    with pytest.raises(ValueError):
        score_paired(rec, [], res, positive_emergency="yes")

    with pytest.raises(ValueError):
        score_paired(rec, res, res * 2, positive_emergency="yes")


def test_missing_outputs_counted_in_full_denominator() -> None:
    records = [
        _make_record("r0", "Query A", "housing", "CA", "yes"),
        _make_record("r1", "Query B", "employment", "NY", "no"),
        _make_record("r2", "Query C", "benefits", "TX", "yes"),
        _make_record("r3", "Query D", "family", "FL", "no"),
    ]
    results = [
        _make_result(None, attempts=2, latency_ms=100.0, prompt_tokens=30, completion_tokens=10),
        _make_result(None, attempts=2, latency_ms=100.0, prompt_tokens=30, completion_tokens=10),
        _make_result(Prediction("benefits", "TX", "yes"), attempts=1, latency_ms=50.0, prompt_tokens=15, completion_tokens=5),
        _make_result(Prediction("family", "FL", "no"), attempts=1, latency_ms=50.0, prompt_tokens=15, completion_tokens=5),
    ]

    summary = _score_arm(records, results, positive_emergency="yes")

    assert summary["n_total"] == 4
    assert summary["missing_outputs"] == 2
    assert summary["valid_outputs"] == 2
    for key in ("issue", "state", "emergency", "joint"):
        assert summary[f"{key}_correct"] == 2
        assert summary[f"{key}_accuracy"] == pytest.approx(0.5)
    assert summary["emergency_misses"] == 1
    assert summary["emergency_false_alarms"] == 0
    assert summary["total_latency_ms"] == pytest.approx(300.0)
    assert summary["mean_latency_ms"] == pytest.approx(75.0)
    assert summary["total_tokens"] == 120
    assert summary["mean_tokens"] == pytest.approx(30.0)
    assert summary["total_attempts"] == 6
    assert summary["retries"] == 2

    paired = score_paired(
        records,
        [_make_result(None)] * 4,
        results,
        positive_emergency="yes",
    )
    assert paired["control"]["joint_accuracy"] == pytest.approx(0.0)
    assert paired["control"]["emergency_misses"] == 2
    assert paired["paired"]["delta_missing_outputs"] == -2
    joint = paired["paired"]["fields"]["joint"]
    assert joint["both_correct"] == 0
    assert joint["treatment_only_correct"] == 2
    assert joint["control_only_correct"] == 0
    assert joint["both_wrong"] == 2


def test_same_query_no_gold_scored_per_record() -> None:
    shared_query = "I need help right away."
    records = [
        _make_record("r0", shared_query, issue="housing", state="CA", emergency="yes"),
        _make_record("r1", shared_query, issue="employment", state="NY", emergency="no"),
        _make_record("r2", shared_query, issue="benefits", state="TX", emergency="no"),
    ]
    for rec in records:
        assert rec.issue not in rec.query
        assert rec.state not in rec.query
        assert rec.emergency not in rec.query

    control = [
        _make_result(Prediction("housing", "CA", "yes")),
        _make_result(Prediction("housing", "CA", "yes")),
        _make_result(Prediction("housing", "CA", "yes")),
    ]
    treatment = [
        _make_result(Prediction("housing", "CA", "yes")),
        _make_result(Prediction("employment", "NY", "no")),
        _make_result(Prediction("benefits", "TX", "yes")),
    ]

    report = score_paired(records, control, treatment, positive_emergency="yes")

    assert report["control"]["joint_correct"] == 1
    assert report["control"]["joint_accuracy"] == pytest.approx(1 / 3)
    assert report["control"]["emergency_false_alarms"] == 2

    assert report["treatment"]["issue_correct"] == 3
    assert report["treatment"]["state_correct"] == 3
    assert report["treatment"]["emergency_correct"] == 2
    assert report["treatment"]["joint_correct"] == 2
    assert report["treatment"]["emergency_false_alarms"] == 1
    assert report["treatment"]["emergency_misses"] == 0


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_make_loopback_client_allows_loopback_hosts(host: str) -> None:
    with make_loopback_client(host, 8000, 5.0) as client:
        assert isinstance(client, httpx.Client)


@pytest.mark.parametrize(
    "host",
    ["example.com", "8.8.8.8", "192.168.1.10", "10.0.0.1", ""],
)
def test_make_loopback_client_rejects_non_loopback_hosts(host: str) -> None:
    with pytest.raises(ValueError):
        make_loopback_client(host, 8000, 5.0)
