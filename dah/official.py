"""Evaluator-only bridge to the three pinned upstream benchmark scorers."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Track = Literal['finqa', 'learned-hands-housing', 'cuad']
PINS: dict[str, tuple[str, str]] = {
    'finqa': ('finqa.py', '845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13'),
    'learned-hands-housing': (
        'learned.py', '7bbae257d64ea9f29d97a25d92bbfca4343f3d2d495fd5c724f75b3ab0671e1a',
    ),
    'cuad': ('cuad.py', '5c56ac9fc82fe56ef77616a1dffba0707e4366ba916f7ab5d3e4434013d0a624'),
}


class OfficialConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    track: Track
    cohort: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,80}$')
    submission: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,80}$')


class OfficialRun(BaseModel):
    run_id: str
    config: OfficialConfig
    revisions: dict[str, str]
    metrics: dict[str, float]


def evaluate(config: OfficialConfig, root: Path) -> tuple[dict[str, str], dict[str, float]]:
    filename, expected = PINS[config.track]
    scorer = root / 'scorers' / filename
    reference = root / 'references' / config.track / f'{config.cohort}.json'
    submission = root / 'submissions' / config.track / f'{config.submission}.json'
    # Score the exact bytes recorded in the run, not mutable files read a second time.
    entries = {name: path.read_bytes() for name, path in (
        ('scorer', scorer), ('reference', reference), ('submission', submission),
    )}
    pins = {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()}
    if pins['scorer'] != expected:
        raise ValueError('Upstream scorer digest does not match the supported revision')
    categories = None
    if config.track == 'cuad':
        categories = (root / 'scorers' / 'category_descriptions.csv').read_bytes()
        pins['categories'] = hashlib.sha256(categories).hexdigest()
        if pins['categories'] != '7499950ee04d2ed2841c0f8ec2ef96b91be039bc2ea3c4edcc36334a465b1f36':
            raise ValueError('CUAD category definitions do not match the supported revision')

    with TemporaryDirectory(dir=root) as location:
        files = {name: Path(location) / f'{name}.json' for name in entries}
        files['scorer'] = Path(location) / 'scorer.py'
        for name, path in files.items():
            path.write_bytes(entries[name])
        if categories is not None:
            (Path(location) / 'category_descriptions.csv').write_bytes(categories)
        completed = subprocess.run(
            [sys.executable, '-m', 'dah.official_upstream', config.track,
             *(str(files[key].resolve()) for key in ('reference', 'submission', 'scorer'))],
            capture_output=True, text=True, timeout=60, check=False,
        )
        if completed.returncode == 3:
            raise ImportError('Upstream scorer dependencies are missing')
        if completed.returncode != 0:
            raise ValueError('Upstream scorer rejected the input')
        metrics: dict[str, float] = json.loads(completed.stdout)
    return pins, metrics


def official_root() -> Path | None:
    location = os.environ.get('DAH_OFFICIAL_DIR')
    return Path(location) if location else None


def load_json(path: Path) -> Any:
    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique)
