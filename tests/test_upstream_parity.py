import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from dah.api import create_app
from dah.official import PINS


@pytest.mark.parametrize(('track', 'ref', 'pred', 'expected'), [
    ('finqa', [{'id': 'one', 'table': [], 'qa': {'program': 'add(1, 2)', 'exe_ans': 3.0}}],
     [{'id': 'one', 'predicted': ['add(', '1', '2', ')', 'EOF']}],
     {'execution_accuracy': 1.0, 'program_accuracy': 1.0}),
    ('learned-hands-housing', {'one': 'Yes', 'two': 'No'}, {'one': 'Yes', 'two': 'Yes'},
     {'balanced_accuracy': .5}),
    ('cuad', {'data': [{'paragraphs': [{'qas': [{'id': 'one', 'answers': [{'text': 'clause'}]},
                                              {'id': 'two', 'answers': []}]}]}]},
     {'one': [{'text': 'clause', 'probability': .95}], 'two': []},
     {'aupr': 1.0, 'prec_at_80_recall': 1.0, 'prec_at_90_recall': 1.0}),
])
def test_real_upstream_scoring(
    track: str, ref: object, pred: object, expected: dict[str, float], tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    import os

    source = os.environ.get('DAH_UPSTREAM_TEST_SCORERS')
    if not source:
        pytest.skip('Set DAH_UPSTREAM_TEST_SCORERS to the pinned upstream source directory')
    monkeypatch.setenv('DAH_OFFICIAL_DIR', str(tmp_path))
    name, expected_hash = PINS[track]
    scorer = tmp_path / 'scorers' / name
    scorer.parent.mkdir()
    shutil.copyfile(Path(source) / name, scorer)
    if track == 'cuad':
        shutil.copyfile(Path(source) / 'category_descriptions.csv', scorer.with_name('category_descriptions.csv'))
    for directory, filename, payload in [('references', 'r', ref), ('submissions', 'p', pred)]:
        path = tmp_path / directory / track / f'{filename}.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload))
    config = {'track': track, 'cohort': 'r', 'submission': 'p'}
    with TestClient(create_app(tmp_path / 'db.sqlite')) as client:
        reply = client.post('/runs/official', json=config)
        assert reply.status_code == 201, reply.text
        assert reply.json()['metrics'] == expected
        assert reply.json()['revisions']['scorer'] == expected_hash
        scorer.write_text('raise RuntimeError("Unpinned code must not run")')
        assert client.post('/runs/official', json=config).status_code == 422
