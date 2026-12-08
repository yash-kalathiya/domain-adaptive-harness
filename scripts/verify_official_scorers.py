"""Download or stage pinned upstream scorers, verify hashes, and run Gate A probes."""

import argparse
import hashlib
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

CUAD_CATEGORIES_FILE = "category_descriptions.csv"
CUAD_CATEGORIES_SHA256 = "7499950ee04d2ed2841c0f8ec2ef96b91be039bc2ea3c4edcc36334a465b1f36"

REQUIRED_TRACK_PROBES: dict[str, str] = {
    "finqa": "test_gatea_finqa_probe.py",
    "learned-hands-housing": "test_gatea_housing_probe.py",
    "cuad": "test_gatea_cuad_probe.py",
}

ARTIFACT_URLS: dict[str, str] = {
    "finqa.py": (
        "https://raw.githubusercontent.com/czyssrs/FinQA/"
        "0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py"
    ),
    "learned.py": (
        "https://raw.githubusercontent.com/HazyResearch/legalbench/"
        "b46bf4ffae90524b2b72aaa30e7745fe9db64481/evaluation.py"
    ),
    "cuad.py": (
        "https://raw.githubusercontent.com/The-Atticus-Project/cuad/"
        "67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/evaluate.py"
    ),
    CUAD_CATEGORIES_FILE: (
        "https://raw.githubusercontent.com/The-Atticus-Project/cuad/"
        "67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/category_descriptions.csv"
    ),
}


@dataclass(frozen=True)
class ArtifactSpec:
    """Pinned upstream scorer artifact name, raw URL, and expected SHA-256."""

    filename: str
    url: str
    sha256: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def artifact_specs() -> list[ArtifactSpec]:
    """Return pinned upstream code/CSV specs using SHA-256 digests from dah.official."""
    root = str(_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    from dah.official import PINS

    specs: list[ArtifactSpec] = []
    for filename, digest in PINS.values():
        url = ARTIFACT_URLS.get(filename)
        if url is None:
            raise RuntimeError(f"Missing pinned upstream URL for {filename}")
        specs.append(ArtifactSpec(filename=filename, url=url, sha256=digest))
    specs.append(
        ArtifactSpec(
            filename=CUAD_CATEGORIES_FILE,
            url=ARTIFACT_URLS[CUAD_CATEGORIES_FILE],
            sha256=CUAD_CATEGORIES_SHA256,
        )
    )
    return specs


def _verify_digest(filename: str, payload: bytes, expected_sha256: str) -> None:
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {filename}: expected {expected_sha256}, got {actual}"
        )


def stage_artifacts(
    scratch_dir: Path,
    specs: list[ArtifactSpec],
    source_dir: Path | None = None,
) -> Path:
    """Stage pinned upstream artifacts in a fresh scratch directory and validate hashes."""
    if source_dir is not None and not source_dir.is_dir():
        raise FileNotFoundError(f"Local scorer source directory not found: {source_dir}")
    scorers_dir = scratch_dir / "scorers"
    scorers_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        client = (
            None
            if source_dir is not None
            else stack.enter_context(httpx.Client(timeout=30.0, follow_redirects=True))
        )
        for spec in specs:
            if client is not None:
                response = client.get(spec.url)
                response.raise_for_status()
                payload = response.content
            else:
                if source_dir is None:
                    raise RuntimeError("Missing source_dir when HTTP client is not initialized")
                local_path = source_dir / spec.filename
                if not local_path.is_file():
                    raise FileNotFoundError(f"Missing local scorer artifact: {local_path}")
                payload = local_path.read_bytes()
            _verify_digest(spec.filename, payload, spec.sha256)
            target = scorers_dir / spec.filename
            target.write_bytes(payload)
            _verify_digest(spec.filename, target.read_bytes(), spec.sha256)
    return scorers_dir


def discover_test_files(repo_root: Path) -> list[Path]:
    """Locate tests/test_upstream_parity.py and all required Gate A track probe files."""
    tests_dir = repo_root / "tests"
    parity = tests_dir / "test_upstream_parity.py"
    if not parity.is_file():
        raise FileNotFoundError(f"Missing required upstream parity test: {parity}")
    required_probes: list[Path] = []
    for track, filename in REQUIRED_TRACK_PROBES.items():
        probe = tests_dir / filename
        if not probe.is_file():
            raise FileNotFoundError(
                f"Missing required Gate A probe test for {track}: {probe}"
            )
        required_probes.append(probe)
    probes = sorted({*required_probes, *tests_dir.glob("test_gatea_*_probe.py")})
    return [parity, *probes]


def verify_junit_report(junit_path: Path, test_files: list[Path]) -> int:
    """Require non-empty JUnit XML execution with zero skips, failures, or errors."""
    if not junit_path.is_file():
        raise RuntimeError(f"Missing JUnit XML report: {junit_path}")
    root = ET.parse(junit_path).getroot()
    if root.tag == "testsuite":
        suites = [root]
    elif root.tag == "testsuites":
        suites = root.findall("testsuite")
    else:
        raise RuntimeError(f"Unexpected JUnit XML root tag: {root.tag}")
    if not suites:
        raise RuntimeError("JUnit XML report contains no testsuite elements")

    total_tests = sum(int(suite.attrib.get("tests", "0")) for suite in suites)
    total_failures = sum(int(suite.attrib.get("failures", "0")) for suite in suites)
    total_errors = sum(int(suite.attrib.get("errors", "0")) for suite in suites)
    total_skipped = sum(
        int(suite.attrib.get("skipped", suite.attrib.get("skips", "0")))
        for suite in suites
    )
    testcases = [case for suite in suites for case in suite.findall("testcase")]

    if total_tests <= 0 or len(testcases) != total_tests:
        raise RuntimeError(
            f"Expected non-empty pytest execution; suite tests={total_tests}, "
            f"recorded testcases={len(testcases)}"
        )
    if total_failures != 0 or total_errors != 0:
        raise RuntimeError(
            f"JUnit XML reported failures={total_failures}, errors={total_errors}"
        )
    if total_skipped != 0:
        raise RuntimeError(f"JUnit XML reported skipped={total_skipped}; skips are forbidden")

    seen_modules: set[str] = set()
    for case in testcases:
        classname = case.attrib.get("classname", "")
        name = case.attrib.get("name", "")
        if case.find("skipped") is not None:
            raise RuntimeError(f"Skipped test case detected: {classname}.{name}")
        if case.find("failure") is not None or case.find("error") is not None:
            raise RuntimeError(f"Failed or errored test case detected: {classname}.{name}")
        seen_modules.update(part for part in classname.split(".") if part)

    for test_file in test_files:
        if test_file.stem not in seen_modules:
            raise RuntimeError(
                f"Expected test cases from {test_file.name}, but none ran in JUnit XML"
            )
    return total_tests


def run_probes(
    repo_root: Path,
    scorers_dir: Path,
    junit_path: Path,
    test_files: list[Path],
) -> int:
    """Run parity and Gate A probe tests in an isolated subprocess and check JUnit counts."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["DAH_UPSTREAM_TEST_SCORERS"] = str(scorers_dir)
    junit_path.unlink(missing_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-v",
        f"--junitxml={junit_path}",
        *(str(path.relative_to(repo_root)) for path in test_files),
    ]
    completed = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"pytest failed with exit code {completed.returncode}")
    return verify_junit_report(junit_path, test_files)


def verify(source_dir: Path | None = None) -> tuple[int, int]:
    """Stage verified upstream scorers in a fresh scratch dir and run all parity/probe tests."""
    repo_root = _repo_root()
    specs = artifact_specs()
    test_files = discover_test_files(repo_root)
    with TemporaryDirectory(prefix="dah-official-verify-") as tmp:
        scratch_dir = Path(tmp)
        scorers_dir = stage_artifacts(scratch_dir, specs, source_dir=source_dir)
        junit_path = scratch_dir / "junit.xml"
        executed = run_probes(repo_root, scorers_dir, junit_path, test_files)
    return len(specs), executed


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for official scorer verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional local directory with pinned upstream scorer files for offline verification.",
    )
    args = parser.parse_args(argv)
    try:
        artifact_count, test_count = verify(source_dir=args.source_dir)
    except (OSError, ValueError, RuntimeError, httpx.HTTPError, ET.ParseError) as exc:
        print(f"Official scorer verification failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Verified {artifact_count} pinned upstream artifacts "
        f"and ran {test_count} probe tests with 0 skips."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
