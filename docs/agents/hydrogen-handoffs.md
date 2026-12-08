# Hydrogen handoffs

Use this guide to delegate a bounded, single-file task to a headless Hydrogen
worker from a pinned worktree before entering [the PR workflow](pull-requests.md).
Repository setup, full CI checks, and review rules live in
[Container and checks](../../README.md#container-and-checks),
[`pyproject.toml`](../../pyproject.toml), and [`pull-requests.md`](pull-requests.md).

## Handoff requirements

1. **Pinned base, one target file, unchanged sandbox.** Anchor the prompt to a
   pinned base commit (`<base-sha>`) and **one target file**. Keep headless
   sandbox permission settings unchanged—do not relax sandbox, approval,
   filesystem, or network restrictions when launching or retrying a worker.
2. **Stdout-only `BEGIN_FILE` / `END_FILE` output.** Instruct the worker not to
   create, edit, or delete any file on disk (including the target file), run
   shell commands, invoke git, or access the network. Require the complete file
   on stdout wrapped in exact markers (no diffs, patches, or `...`):

   ```text
   BEGIN_FILE <relative/path>
   <complete file contents>
   END_FILE
   ```

3. **Exact signature and working call example.** When calling internal Python
   APIs directly, provide the exact signature, return shape, and a working
   inline call against an already-staged `root` so the worker does not confuse
   HTTP JSON payloads with Python models.

## `dah.official.evaluate` contract and working call

This worked example comes from the development scorer branch. Use it only
when the pinned base contains `dah/official.py` and `tests/test_upstream_parity.py`;
otherwise substitute an existing interface and test at that base. The HTTP tests
post JSON to `POST /runs/official`, whereas `dah/official.py` exposes:

```python
dah.official.evaluate(config: OfficialConfig, root: Path) -> tuple[dict[str, str], dict[str, float]]
```

- `digests` maps `"scorer"`, `"reference"`, and `"submission"` (plus
  `"categories"` when `config.track == "cuad"`) to lowercase SHA-256 hex digests.
- `metrics` maps metric names to `float` values parsed from `dah.official_upstream` stdout.
- Missing inputs raise `FileNotFoundError`; `scorer` or `category_descriptions.csv`
  digest mismatches raise `ValueError`; subprocess exit `3` raises `ImportError`;
  other non-zero exits raise `ValueError`; malformed stdout raises `json.JSONDecodeError`.

Given `root` already staged with `scorers/`, `references/<track>/<cohort>.json`,
and `submissions/<track>/<submission>.json`, as in the scorer branch's
`tests/test_upstream_parity.py`:

```python
from pathlib import Path

from dah.official import OfficialConfig, evaluate

digests, metrics = evaluate(OfficialConfig(track="finqa", cohort="r", submission="p"), root)
```

## Reusable scorer-test prompt

Replace `<base-sha>` with the pinned worktree commit SHA before sending:

````markdown
Implement a unit test module for `dah.official.evaluate` against pinned base `<base-sha>`.

Scope & constraints:
- Pinned base: `<base-sha>`
- Target file (one file only): `tests/test_official_evaluate.py`
- Stdout-only: do NOT create, edit, or modify any file on disk (including `tests/test_official_evaluate.py`), and do not run shell commands, git, or network requests.

Context:
- Assume `root` (`tmp_path`) is already staged with `scorers/<filename>` (plus `category_descriptions.csv` for `cuad`), `references/<track>/<cohort>.json`, and `submissions/<track>/<submission>.json` matching `PINS` and `tests/test_upstream_parity.py`.
- Exact signature in `dah/official.py`:
  `dah.official.evaluate(config: OfficialConfig, root: Path) -> tuple[dict[str, str], dict[str, float]]`
- Working example inline (given `root` is staged):
  ```python
  from pathlib import Path
  from dah.official import OfficialConfig, evaluate

  digests, metrics = evaluate(OfficialConfig(track="finqa", cohort="r", submission="p"), root)
  ```
- Cover without requiring `DAH_UPSTREAM_TEST_SCORERS`:
  1. Valid pinned bytes + mocked `subprocess.run` returning exit `0` and JSON metrics: verify `(digests, metrics)` returns SHA-256 digests (`scorer`, `reference`, `submission`, and `categories` for `cuad`) and `float` metrics.
  2. Tampered `scorer` bytes (and tampered `category_descriptions.csv` for `cuad`) raise `ValueError` before `subprocess.run` is invoked; missing inputs raise `FileNotFoundError`.
  3. Subprocess exit `3` raises `ImportError`, other non-zero exits raise `ValueError`, and malformed stdout raises `json.JSONDecodeError` (`ValueError`).
  4. Type-check cleanly under strict `mypy` (`strict = true`) and pass `ruff check` (`line-length = 100`).

Output format (stdout only; no diffs, snippets, or `...`):
BEGIN_FILE tests/test_official_evaluate.py
<complete file contents>
END_FILE
````

## Acceptance and checks

1. **Treat missing or malformed output as failed, even on exit `0`.**
   Verify the worktree is untouched and stdout contains one complete, non-empty
   `BEGIN_FILE <target-path>` / `END_FILE` block with no diff markers or
   truncation. Exit code `0` with missing, partial, or malformed output is a
   **failed** handoff.
2. **Keep headless sandbox permission settings unchanged and preserve file mode.**
   Keep the headless runner's sandbox permission settings unchanged across
   invocations and retries (do not widen write/approval/network permissions—not
   merely filesystem mode bits). When the caller writes the validated
   `BEGIN_FILE` / `END_FILE` payload to disk, preserve existing mode bits on
   modified files and use `0644` for new files.
3. **Run targeted `pytest`, `ruff`, and strict `mypy`.**
   Using the environment and settings in
   [Container and checks](../../README.md#container-and-checks) and
   [`pyproject.toml`](../../pyproject.toml), run targeted checks before
   requesting reviewers in [the PR workflow](pull-requests.md):

   ```sh
   uv run --locked --group comparison python -m pytest tests/test_official_evaluate.py tests/test_upstream_parity.py
   uv run --locked --group comparison ruff check tests/test_official_evaluate.py
   uv run --locked --group comparison mypy tests/test_official_evaluate.py
   ```

   Run the full `pytest`, `ruff`, and `mypy` checks in
   [Container and checks](../../README.md#container-and-checks) before opening
   or updating a PR.
4. **Retry narrowly.**
   On failure, retry on the same `<base-sha>` and single target file, passing
   only the exact error or violated contract item; stop and escalate if the
   same failure repeats.
