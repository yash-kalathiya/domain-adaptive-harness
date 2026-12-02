from dah.benchmarks import score, synthetic_finance
from dah.contracts import Candidate


def test_finance_scorer_handles_out_of_range_outputs() -> None:
    result = score(synthetic_finance(), Candidate(answer="1e1000000"))
    assert result.correct is False
