import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

from scripts.housing_measurement import measure

SHA = "d52209b99172d18d273f3bc2a03ecb9c43a8eb15e82002b6377f9b5b58a94d5c"
SYSTEM_PROMPT = "Does this narrative raise a housing issue? Respond only Yes or No."


def _add_usage(usage: object, totals: dict[str, int]) -> bool:
    if not isinstance(usage, dict):
        return False
    parsed: dict[str, int] = {}
    for key in totals:
        val = usage.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            return False
        parsed[key] = val
    for key, val in parsed.items():
        totals[key] += val
    return True


def _latency_stats(values: list[float]) -> dict[str, float | int] | None:
    lat = sorted(values)
    if not lat:
        return None
    return {
        "count": len(lat),
        "min_s": round(lat[0], 4),
        "median_s": round(statistics.median(lat), 4),
        "mean_s": round(statistics.fmean(lat), 4),
        "max_s": round(lat[-1], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{int(args.port)}/v1/chat/completions"
    latencies_s: list[float] = []
    timeout_latencies_s: list[float] = []
    truncations = 0
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage_complete = True

    with httpx.Client(
        trust_env=False, follow_redirects=False, timeout=float(args.timeout)
    ) as client:

        def answer(prompt: str) -> str:
            nonlocal truncations, usage_complete
            t0 = time.perf_counter()
            try:
                resp = client.post(
                    url,
                    json={
                        "model": str(args.model),
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0,
                        "seed": 42,
                        "max_tokens": 256,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
            except httpx.TimeoutException:
                timeout_latencies_s.append(time.perf_counter() - t0)
                usage_complete = False
                raise TimeoutError("request timed out") from None
            latencies_s.append(time.perf_counter() - t0)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise TypeError("expected JSON object")
            choices = data.get("choices")
            if not isinstance(choices, list):
                raise TypeError("expected choices list")
            if not choices:
                raise ValueError("missing choice")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("expected choice object")
            finish_reason = choice.get("finish_reason")
            if not isinstance(finish_reason, str):
                raise TypeError("expected string finish_reason")
            if finish_reason not in ("stop", "length"):
                raise ValueError("unexpected finish_reason")
            if not _add_usage(data.get("usage"), usage_totals):
                usage_complete = False
            if finish_reason == "length":
                truncations += 1
                return ""
            msg = choice.get("message")
            if not isinstance(msg, dict):
                raise TypeError("expected message object")
            content = msg.get("content")
            return content if isinstance(content, str) else ""

        measurement = measure(Path(args.train), SHA, Path(args.scorer), answer)

    out: dict[str, object] = {
        "measurement": measurement,
        "truncations": truncations,
        "latencies": _latency_stats(latencies_s),
        "timeout_latencies": _latency_stats(timeout_latencies_s),
        "usage": usage_totals if usage_complete and latencies_s else None,
    }
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
