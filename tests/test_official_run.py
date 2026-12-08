import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from dah.api import create_app


def test_official_score_is_persisted_and_legacy_route_still_works(tmp_path: Path) -> None:
    db = tmp_path / 'runs.sqlite3'
    with patch.dict('os.environ', {'DAH_OFFICIAL_DIR': str(tmp_path)}), patch(
        'dah.api.evaluate_official',
        return_value=({'scorer': 'pinned', 'reference': 'ref', 'submission': 'pred'}, {'aupr': 1.0}),
    ):
        with TestClient(create_app(db)) as client:
            saved = client.post('/runs/official', json={
                'track': 'cuad', 'cohort': 'synthetic', 'submission': 'p1',
            })
            assert saved.status_code == 201
            run_id = saved.json()['run_id']
            legacy = client.post('/runs', json={'workflow': 'fixture', 'arm': 'A0', 'task_limit': 1})
            assert legacy.status_code == 202
            record = {}
            for _ in range(100):
                record = client.get('/runs/' + legacy.json()['run_id']).json()
                if record['status'] == 'completed':
                    break
                time.sleep(0.01)
            assert record['status'] == 'completed'
            metrics_url = f"/runs/{legacy.json()['run_id']}/metrics"
            metrics = client.get(metrics_url).json()
            assert metrics['saved_cases'] == 1
            assert metrics['cpu_percent'] is None
        with TestClient(create_app(db)) as client:
            assert client.get(f'/runs/official/{run_id}').json() == saved.json()
            assert client.get(metrics_url).json() == metrics
            assert client.get('/runs/official/missing').status_code == 404
