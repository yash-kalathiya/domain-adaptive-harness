import json
from hashlib import sha256
from pathlib import Path

import pytest
from runtime_acceptance import complete, connect

__all__ = ["complete", "connect"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def selection_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("dah.benchmarks.FINQA_PAIRED_IDS", tuple(
        f"SYN/{i}/page_1.pdf-1" for i in (48, 42, 8, 29, 71, 75)
    ))
    monkeypatch.setattr("dah.benchmarks.FINQA_PILOT_RESERVE_IDS", tuple(
        f"SYN/{i}/page_1.pdf-1"
        for i in sorted(range(80), key=lambda i: sha256(f"42:SYN/{i}/page_1.pdf-1".encode()).digest())[:24]
    ))
    rows = [
        {
            "id": f"SYN/{index}/page_1.pdf-1",
            "pre_text": [], "post_text": [],
            "table": [["metric", "2024", "2023"], ["Revenue", "80", "20"]],
            "qa": {
                "question": "What was the change in Revenue?" if index % 2 else
                            "What was the sum of Revenue?",
                "exe_ans": "60" if index % 2 else "100",
                "program": "subtract(80, 20)" if index % 2 else "add(80, 20)",
                "gold_inds": {"table_1": "Revenue"},
            },
        }
        for index in range(80)
    ]
    directory = tmp_path / "selection"
    directory.mkdir()
    source = directory / "test.json"
    source.write_text(json.dumps(rows))
    return source
