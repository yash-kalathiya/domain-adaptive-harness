from collections import Counter
from math import ceil

from pydantic import BaseModel

from dah.contracts import Result


class SavedMetrics(BaseModel):
    expected_cases: int
    saved_cases: int
    outcomes: dict[str, int]
    correct: int
    scored: int
    grounded: int
    grounding_assessed: int
    prompt_tokens: int | None
    completion_tokens: int | None
    prompt_token_cases: int
    completion_token_cases: int
    latency_cases: int
    median_latency_ms: float | None
    p95_latency_ms: float | None
    cpu_percent: None = None
    gpu_percent: None = None
    peak_ram_bytes: None = None
    peak_vram_bytes: None = None
    resource_scope: str = 'unavailable: no attributed instrumentation'


def summarize(results: list[Result], expected_cases: int) -> SavedMetrics:
    scored = [r.score for r in results if r.score is not None]
    prompt = [r.usage['prompt_tokens'] for r in results if 'prompt_tokens' in r.usage]
    completion = [r.usage['completion_tokens'] for r in results if 'completion_tokens' in r.usage]
    latency = sorted(r.latency_ms for r in results if r.latency_ms > 0)
    middle = len(latency) // 2
    median = (latency[middle] + latency[(len(latency) - 1) // 2]) / 2 if latency else None
    return SavedMetrics(
        expected_cases=expected_cases, saved_cases=len(results),
        outcomes=dict(Counter(r.status for r in results)),
        correct=sum(s.correct for s in scored), scored=len(scored),
        grounded=sum(s.grounded is True for s in scored),
        grounding_assessed=sum(s.grounded is not None for s in scored),
        prompt_tokens=sum(prompt) if prompt else None,
        completion_tokens=sum(completion) if completion else None,
        prompt_token_cases=len(prompt), completion_token_cases=len(completion),
        latency_cases=len(latency), median_latency_ms=median,
        p95_latency_ms=latency[ceil(.95 * len(latency)) - 1] if latency else None,
    )
