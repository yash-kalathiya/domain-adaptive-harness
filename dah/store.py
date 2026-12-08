import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from dah.contracts import Result, RunConfig, RunRecord, RunStatus, TraceEvent
from dah.official import OfficialConfig, OfficialRun

TRACE_LIST = TypeAdapter(list[TraceEvent])


def _record(db: sqlite3.Connection, run_id: str) -> RunRecord | None:
    row = db.execute("SELECT record FROM runs WHERE run_id=?", (run_id,)).fetchone()
    return RunRecord.model_validate_json(row[0]) if row else None


def _results(db: sqlite3.Connection, run_id: str) -> list[Result]:
    rows = db.execute("SELECT result FROM artifacts WHERE run_id=? ORDER BY rowid", (run_id,))
    return [Result.model_validate_json(row[0]) for row in rows]


def saved_development(path: Path, run_id: str) -> tuple[RunRecord, list[Result]]:
    """Read one complete development Evaluation Run, without opening it for writes."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        record = _record(db, run_id)
        if record is None:
            raise ValueError("Development Evaluation Run not found")
        results = _results(db, run_id)
    if record.run_id != run_id or len(results) != record.config.task_limit:
        raise ValueError("Development Evaluation Run does not have its full result cohort")
    if record.status != "completed" or record.config.split != "development":
        raise ValueError("A completed development run is required")
    return record, results


class RunStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                record TEXT NOT NULL,
                active TEXT
            );
            CREATE TABLE IF NOT EXISTS artifacts (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                task_id TEXT NOT NULL,
                result TEXT NOT NULL,
                trace TEXT NOT NULL,
                PRIMARY KEY (run_id, task_id)
            );
            CREATE TABLE IF NOT EXISTS active_events (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                event TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS official_runs (
                run_id TEXT PRIMARY KEY,
                record TEXT NOT NULL
            );
        """)

    def close(self) -> None:
        self.db.close()

    def submit(self, config: RunConfig, revisions: dict[str, str]) -> RunRecord:
        run = RunRecord(run_id=uuid4().hex, status="queued", config=config, revisions=revisions)
        self.db.execute(
            "INSERT INTO runs(run_id, status, record) VALUES (?, ?, ?)",
            (run.run_id, run.status, run.model_dump_json()),
        )
        return run

    def get(self, run_id: str) -> RunRecord | None:
        return _record(self.db, run_id)

    def save_official(
        self, config: OfficialConfig, revisions: dict[str, str], metrics: dict[str, float]
    ) -> OfficialRun:
        run = OfficialRun(run_id=uuid4().hex, config=config, revisions=revisions, metrics=metrics)
        self.db.execute(
            "INSERT INTO official_runs(run_id, record) VALUES (?,?)",
            (run.run_id, run.model_dump_json()),
        )
        return run

    def get_official(self, run_id: str) -> OfficialRun | None:
        row = self.db.execute("SELECT record FROM official_runs WHERE run_id=?", (run_id,)).fetchone()
        return OfficialRun.model_validate_json(row[0]) if row else None

    def claim(self) -> RunRecord | None:
        row = self.db.execute(
            """UPDATE runs SET status='running',
                       record=json_set(record, '$.status', 'running')
               WHERE run_id=(SELECT run_id FROM runs WHERE status='queued' ORDER BY rowid LIMIT 1)
               RETURNING record"""
        ).fetchone()
        return RunRecord.model_validate_json(row[0]) if row else None

    def finish(self, run_id: str, status: RunStatus, error: str | None = None) -> None:
        self.db.execute(
            """UPDATE runs SET status=?, record=json_set(record, '$.status', ?, '$.error', ?)
               WHERE run_id=?""",
            (status, status, error, run_id),
        )

    def start_task(self, run_id: str, task_id: str, trace_id: str, backend: str) -> None:
        pending = Result(task_id=task_id, trace_id=trace_id, status="interrupted", backend=backend)
        self.db.execute(
            "UPDATE runs SET active=? WHERE run_id=?", (pending.model_dump_json(), run_id)
        )

    def save(self, run_id: str, result: Result, trace: list[TraceEvent]) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.execute(
                "INSERT INTO artifacts VALUES (?,?,?,?)",
                (run_id, result.task_id, result.model_dump_json(), TRACE_LIST.dump_json(trace)),
            )
            self.db.execute("UPDATE runs SET active=NULL WHERE run_id=?", (run_id,))
            self.db.execute("DELETE FROM active_events WHERE run_id=?", (run_id,))
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def recover(self) -> None:
        for run_id, active in self.db.execute(
            "SELECT run_id,active FROM runs WHERE status='running'"
        ).fetchall():
            if active:
                result = Result.model_validate_json(active)
                result.detail = "Service stopped during task execution"
                trace = self.active_trace(run_id)
                trace.append(
                    TraceEvent(
                        task_id=result.task_id,
                        trace_id=result.trace_id,
                        kind="terminal",
                        detail={"status": "interrupted", "detail": result.detail},
                    )
                )
                self.save(run_id, result, trace)
            self.finish(run_id, "interrupted", "Service stopped before the run completed")

    def results(self, run_id: str) -> list[Result]:
        return _results(self.db, run_id)

    def traces(self, run_id: str) -> list[TraceEvent]:
        rows = self.db.execute(
            "SELECT trace FROM artifacts WHERE run_id=? ORDER BY rowid", (run_id,)
        )
        return [
            event for row in rows for event in TRACE_LIST.validate_json(row[0])
        ] + self.active_trace(run_id)

    def append(self, run_id: str, event: TraceEvent) -> None:
        self.db.execute("INSERT INTO active_events VALUES (?,?)", (run_id, event.model_dump_json()))

    def active_trace(self, run_id: str) -> list[TraceEvent]:
        rows = self.db.execute(
            "SELECT event FROM active_events WHERE run_id=? ORDER BY rowid", (run_id,)
        )
        return [TraceEvent.model_validate_json(row[0]) for row in rows]
