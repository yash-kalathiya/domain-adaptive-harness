import asyncio
import fcntl
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from functools import partial
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from inspect import getsource, signature
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import ValidationError

from dah import domain, engine
from dah.benchmarks import Benchmarks, numeric, score
from dah.contracts import (
    BENCHMARK_REVISION_HEADER,
    MODEL_REVISION_HEADER,
    STUDY_PINS_HEADER,
    Result,
    RunConfig,
    RunRecord,
    StudyPins,
    TraceEvent,
)
from dah.engine import Execution, execute
from dah.model import Model, OpenAIModel
from dah.official import OfficialConfig, OfficialRun, official_root
from dah.official import evaluate as evaluate_official
from dah.run_metrics import SavedMetrics, summarize
from dah.scripted import fixture_model
from dah.store import RunStore

logger = logging.getLogger(__name__)


def source_revision() -> str:
    directory = Path(__file__).parent
    digest = sha256()
    for path in sorted([*directory.glob("*.py"), *directory.glob("adapters/*.json")]):
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


SERVICE_REVISION = source_revision()
SCORER_REVISION = sha256((getsource(numeric) + getsource(score)).encode()).hexdigest()


def pinned_prompt() -> str:
    return f"{engine.PROMPT_REVISION}:{sha256(getsource(domain.prompt).encode()).hexdigest()}"


def pinned_adapter(workflow: str) -> str:
    adapter = domain.manifest(workflow)
    return f"{adapter.version}:{sha256(adapter.model_dump_json().encode()).hexdigest()}"


def revisions(
    config: RunConfig,
    benchmarks: Benchmarks,
    local_model: OpenAIModel | None,
    *,
    pinned: bool = False,
) -> dict[str, str]:
    bench = benchmarks.load(config)
    snapshot = {
        "service": SERVICE_REVISION,
        "benchmark": bench.revision,
        "model": local_model.revision
        if config.model_profile == "local" and local_model
        else "scripted-development-v1",
        "prompt": engine.PROMPT_REVISION,
        "adapter": domain.manifest(config.workflow).version if config.arm == "A3" else "disabled",
    }

    if pinned:
        if (
            config.harness != "python"
            or config.arm not in {"A2", "A3"}
            or (config.model_profile != "local" or local_model is None)
        ):
            raise ValueError("Study pins require the local model and Python A2 or A3")
        if config.task_limit > len(bench.examples):
            raise ValueError(
                f"task_limit: expected {config.task_limit} cases, configured {len(bench.examples)}"
            )
        # Python's Execution.step delegates the output cap to the model method's default.
        output_tokens = signature(local_model.complete).parameters["max_tokens"].default
        snapshot.update(
            model_name=local_model.name,
            prompt=pinned_prompt(),
            adapter=pinned_adapter(config.workflow) if config.arm == "A3" else "disabled",
            scorer=SCORER_REVISION,
            model_calls=str(engine.STEP_LIMIT),
            tool_calls=str(engine.TOOL_LIMIT),
            context_bytes=str(engine.CONTEXT_BUDGET),
            task_seconds=str(engine.TIME_LIMIT),
            output_tokens=str(output_tokens),
        )

    if config.harness == "deepseek":
        try:
            snapshot["runtime"] = version("deepseek-harness-sdk")
            snapshot["runtime_bundle"] = version("deepseek-harness-runtime-bin")
        except PackageNotFoundError as exc:
            raise ValueError("Install the comparison dependency group for DeepSeek") from exc
    return snapshot


async def execute_run(
    store: RunStore,
    run: RunRecord,
    benchmarks: Benchmarks,
    local_model: OpenAIModel | None,
) -> None:
    config = run.config
    if (
        revisions(config, benchmarks, local_model, pinned="scorer" in run.revisions)
        != run.revisions
    ):
        raise ValueError("The saved run configuration no longer matches the service")
    benchmark = benchmarks.load(config)
    for example in benchmark.examples[: config.task_limit]:
        model: Model
        if config.model_profile == "local":
            if local_model is None:
                raise ValueError("The local model profile is unavailable")
            model = local_model
        else:
            model = fixture_model(example.prepared, config)
        task_id = example.prepared.task.task_id
        trace_id = uuid4().hex
        store.start_task(run.run_id, task_id, trace_id, model.revision)
        trace = []
        try:
            execution = Execution(
                example.prepared,
                config,
                model,
                trace_id,
                partial(store.append, run.run_id),
            )
            trace = execution.trace
            result, trace = await execute(execution)
            result.score = score(example, result.candidate)
        except Exception as exc:
            logger.exception("Task %s failed during Evaluation Run %s", task_id, run.run_id)
            detail = f"Task could not complete ({type(exc).__name__})"
            trace.append(
                TraceEvent(
                    task_id=task_id,
                    trace_id=trace_id,
                    kind="infrastructure_error",
                    detail={"message": detail},
                )
            )
            result = Result(
                task_id=task_id,
                trace_id=trace_id,
                status="error",
                backend=model.revision,
                detail=detail,
            )
        store.save(run.run_id, result, trace)


async def worker(
    store: RunStore,
    wake: asyncio.Event,
    benchmarks: Benchmarks,
    local_model: OpenAIModel | None,
) -> None:
    while True:
        run = store.claim()
        if run is None:
            await wake.wait()
            wake.clear()
            continue
        try:
            await execute_run(store, run, benchmarks, local_model)
        except Exception as exc:
            logger.exception("Evaluation Run %s failed", run.run_id)
            store.finish(run.run_id, "failed", f"Run could not complete ({type(exc).__name__})")
        else:
            store.finish(run.run_id, "completed")


async def get_store(request: Request) -> RunStore:
    store: RunStore = request.app.state.store
    return store


Store = Annotated[RunStore, Depends(get_store)]


async def require_run(run_id: str, store: Store) -> RunRecord:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(404, "Evaluation Run not found")
    return run


ExistingRun = Annotated[RunRecord, Depends(require_run)]


def create_app(
    path: Path | None = None,
    *,
    model_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    database = path or Path(os.environ.get("DAH_DATABASE", "data/runs.sqlite3"))

    benchmark_dir = Path(os.environ.get("DAH_FINQA", "data/finqa"))
    heldout_manifest = os.environ.get("DAH_HELDOUT_MANIFEST")
    model_url = os.environ.get("DAH_MODEL_URL")
    evaluator_dir = official_root()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        database.parent.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(
            transport=model_transport,
            timeout=120,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            with database.with_suffix(database.suffix + ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                store = RunStore(database)
                try:
                    store.recover()
                    benchmarks = Benchmarks(
                        benchmark_dir, Path(heldout_manifest) if heldout_manifest else None
                    )
                    local_model = (
                        OpenAIModel(
                            model_url,
                            os.environ.get("DAH_MODEL_NAME", "qwen3-4b"),
                            os.environ.get("DAH_MODEL_REVISION", "local-unpinned"),
                            client,
                        )
                        if model_url
                        else None
                    )
                    wake = asyncio.Event()
                    app.state.store = store
                    app.state.wake = wake
                    app.state.benchmarks = benchmarks
                    app.state.local_model = local_model
                    task = asyncio.create_task(worker(store, wake, benchmarks, local_model))
                    try:
                        yield
                    finally:
                        task.cancel()
                        with suppress(asyncio.CancelledError):
                            await task
                finally:
                    store.close()

    app = FastAPI(title="Domain-Adaptive Harness", lifespan=lifespan)

    @app.post("/runs/official", status_code=201)
    async def score_submission(config: OfficialConfig, store: Store) -> OfficialRun:
        if evaluator_dir is None:
            raise HTTPException(404, "Official scoring is not configured")
        try:
            pins, metrics = await asyncio.to_thread(evaluate_official, config, evaluator_dir)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Configured evaluator input not found") from exc
        except (ValueError, TypeError, KeyError, AssertionError) as exc:
            raise HTTPException(422, "Invalid evaluator inputs or scorer revision") from exc
        except ImportError as exc:
            raise HTTPException(503, "Official scorer dependencies are missing") from exc
        except TimeoutExpired as exc:
            raise HTTPException(504, "Official scorer exceeded its time limit") from exc
        return store.save_official(config, {**pins, "service": SERVICE_REVISION}, metrics)

    @app.get("/runs/official/{run_id}")
    async def official_result(run_id: str, store: Store) -> OfficialRun:
        result = store.get_official(run_id)
        if result is None:
            raise HTTPException(404, "Official Evaluation Run not found")
        return result

    @app.post("/runs", status_code=202)
    async def submit(
        config: RunConfig,
        store: Store,
        request: Request,
        expected_benchmark: Annotated[str | None, Header(alias=BENCHMARK_REVISION_HEADER)] = None,
        expected_model: Annotated[str | None, Header(alias=MODEL_REVISION_HEADER)] = None,
        study_pins: Annotated[str | None, Header(alias=STUDY_PINS_HEADER)] = None,
    ) -> RunRecord:
        local_model: OpenAIModel | None = request.app.state.local_model
        benchmarks: Benchmarks = request.app.state.benchmarks
        if config.model_profile == "local" and local_model is None:
            raise HTTPException(422, "Configure a local model profile first")
        if config.split == "heldout" and config.model_profile != "local":
            raise HTTPException(422, "Held-out Evaluation Runs must use the local model")
        if config.workflow == "fixture" and (config.split != "development" or config.arm != "A0"):
            raise HTTPException(422, "The arithmetic fixture supports development A0")
        if config.harness == "deepseek" and (
            config.split != "development"
            or config.arm not in {"A2", "A3"}
            or config.model_profile != "local"
        ):
            raise HTTPException(422, "DeepSeek comparison supports local development A2 and A3")
        try:
            pins = StudyPins.model_validate_json(study_pins) if study_pins is not None else None
        except ValidationError as exc:
            errors = "; ".join(
                f"{'.'.join(map(str, error['loc'])) or 'header'}: {error['msg']}"
                for error in exc.errors()
            )
            raise HTTPException(422, f"Invalid {STUDY_PINS_HEADER}: {errors}") from exc
        try:
            snapshot = revisions(config, benchmarks, local_model, pinned=pins is not None)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        mismatches = pins.mismatches(snapshot) if pins else []
        for name, expected in (("benchmark", expected_benchmark), ("model", expected_model)):
            if expected is not None and snapshot[name] != expected:
                mismatches.append(f"{name}: expected {expected!r}, configured {snapshot[name]!r}")
        if mismatches:
            raise HTTPException(412, "; ".join(mismatches))
        run = store.submit(config, snapshot)
        request.app.state.wake.set()
        return run

    @app.get("/runs/{run_id}")
    async def status(run: ExistingRun) -> RunRecord:
        return run

    @app.get("/runs/{run_id}/results")
    async def results(run: ExistingRun, store: Store) -> list[Result]:
        return store.results(run.run_id)

    @app.get("/runs/{run_id}/metrics")
    async def metrics(run: ExistingRun, store: Store) -> SavedMetrics:
        return summarize(store.results(run.run_id), run.config.task_limit)

    @app.get("/runs/{run_id}/traces")
    async def traces(run: ExistingRun, store: Store) -> list[TraceEvent]:
        return store.traces(run.run_id)

    return app
