"""Deterministic unit tests for fail-closed behavior in scripts/verify_official_scorers.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import verify_official_scorers

REQUIRED_TEST_FILENAMES: tuple[str, ...] = (
    "test_upstream_parity.py",
    *verify_official_scorers.REQUIRED_TRACK_PROBES.values(),
)


def _create_required_test_files(repo_root: Path) -> list[Path]:
    tests_dir = repo_root / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename in REQUIRED_TEST_FILENAMES:
        path = tests_dir / filename
        path.write_text("# placeholder test module\n", encoding="utf-8")
        created.append(path)
    return created


def _write_junit_report(
    junit_path: Path,
    test_files: list[Path],
    *,
    suite_skipped: str = "0",
    skipped_stem: str | None = None,
) -> None:
    lines = [
        (
            f'<testsuite name="pytest" tests="{len(test_files)}" '
            f'failures="0" errors="0" skipped="{suite_skipped}">'
        )
    ]
    for test_file in test_files:
        classname = f"tests.{test_file.stem}"
        if test_file.stem == skipped_stem:
            lines.append(f'  <testcase classname="{classname}" name="test_case">')
            lines.append('    <skipped message="externally skipped" />')
            lines.append("  </testcase>")
        else:
            lines.append(f'  <testcase classname="{classname}" name="test_case" />')
    lines.append("</testsuite>")
    junit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_discover_test_files_accepts_all_required_files(tmp_path: Path) -> None:
    """Discover parity and all explicit track probe files when present."""
    _create_required_test_files(tmp_path)
    discovered = verify_official_scorers.discover_test_files(tmp_path)
    assert [path.name for path in discovered] == [
        "test_upstream_parity.py",
        "test_gatea_cuad_probe.py",
        "test_gatea_finqa_probe.py",
        "test_gatea_housing_probe.py",
    ]


@pytest.mark.parametrize("missing_filename", REQUIRED_TEST_FILENAMES)
def test_discover_test_files_rejects_missing_required_file(
    tmp_path: Path, missing_filename: str
) -> None:
    """Fail closed when any individual required parity or track probe file is missing."""
    _create_required_test_files(tmp_path)
    (tmp_path / "tests" / missing_filename).unlink()
    with pytest.raises(FileNotFoundError, match=missing_filename):
        verify_official_scorers.discover_test_files(tmp_path)


@pytest.mark.parametrize("suite_skipped", ["1", "0"])
def test_verify_junit_report_rejects_skipped_case(
    tmp_path: Path, suite_skipped: str
) -> None:
    """Reject JUnit XML reports containing skipped test cases regardless of suite header."""
    test_files = _create_required_test_files(tmp_path)
    junit_path = tmp_path / "junit.xml"
    _write_junit_report(
        junit_path,
        test_files,
        suite_skipped=suite_skipped,
        skipped_stem="test_gatea_finqa_probe",
    )
    with pytest.raises(RuntimeError, match=r"[Ss]kip"):
        verify_official_scorers.verify_junit_report(junit_path, test_files)


def test_verify_junit_report_rejects_missing_test_file_execution(tmp_path: Path) -> None:
    """Reject JUnit XML when a required test file produced zero executed testcases."""
    test_files = _create_required_test_files(tmp_path)
    junit_path = tmp_path / "junit.xml"
    _write_junit_report(junit_path, test_files[:-1])
    with pytest.raises(RuntimeError, match=test_files[-1].name):
        verify_official_scorers.verify_junit_report(junit_path, test_files)


def test_stage_artifacts_and_cli_reject_bad_artifact_pin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject tampered local artifacts whose SHA-256 differs from the pinned digest."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    scratch_dir = tmp_path / "scratch"
    specs = verify_official_scorers.artifact_specs()
    for spec in specs:
        (source_dir / spec.filename).write_bytes(b"tampered-artifact-content\n")

    with pytest.raises(ValueError, match=r"^SHA-256 mismatch for "):
        verify_official_scorers.stage_artifacts(scratch_dir, specs, source_dir=source_dir)
    assert not (scratch_dir / "scorers" / specs[0].filename).exists()

    exit_code = verify_official_scorers.main(["--source-dir", str(source_dir)])
    assert exit_code == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_run_probes_clears_pytest_addopts_and_disables_plugin_autoload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clear PYTEST_ADDOPTS and disable third-party plugin autoload in probe subprocess."""
    test_files = _create_required_test_files(tmp_path)
    scorers_dir = tmp_path / "scorers"
    scorers_dir.mkdir()
    junit_path = tmp_path / "junit.xml"
    captured_env: dict[str, str] = {}

    monkeypatch.setenv("PYTEST_ADDOPTS", "-k deselected")
    monkeypatch.setenv("PYTHONPATH", "/tmp/external-pythonpath")
    monkeypatch.setenv("PYTHONHOME", "/tmp/external-pythonhome")

    def fake_run(
        cmd: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        assert cwd == tmp_path
        assert check is False
        captured_env.update(env)
        _write_junit_report(junit_path, test_files)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    executed = verify_official_scorers.run_probes(tmp_path, scorers_dir, junit_path, test_files)

    assert executed == len(test_files)
    assert "PYTEST_ADDOPTS" not in captured_env
    assert "PYTHONPATH" not in captured_env
    assert "PYTHONHOME" not in captured_env
    assert captured_env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert captured_env["DAH_UPSTREAM_TEST_SCORERS"] == str(scorers_dir)
