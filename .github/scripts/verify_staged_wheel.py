"""Compare both staged artifacts and exercise an exact wheel outside the checkout."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_windows_wheel_runtime import require

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
PHYSICS = (
    "test_operator_strict_linearity",
    "test_steady_solver_residual_rest_basic_state",
    "test_time_integration_stability_and_convergence_to_steady",
    "test_gill_tropical_heating_response",
    "test_direct_dense_matrix_t5l5",
    "test_benchmark_steady_solver_3d_basic_state_t42l20_equilibrated",
)


def digest(path: Path) -> str:
    require(path.is_file() and not path.is_symlink(), f"missing regular file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_staging(assets: Path, pypi: Path, seal_hash: str, subset_hash: str) -> None:
    """Tie the downloaded bytes to the two immutable outputs of stage-release."""
    seal = assets / "RELEASE-APPROVAL.json"
    manifest = pypi / "manifest.json"
    require(digest(seal) == seal_hash, "release approval manifest changed")
    require(digest(manifest) == subset_hash, "PyPI manifest changed")
    release = json.loads(seal.read_bytes())
    subset = json.loads(manifest.read_bytes())
    files = release["files"]
    dist = pypi / "dist"
    require(release["pypi_manifest_sha256"] == subset_hash, "different PyPI subset sealed")
    for key in ("repository", "run_id", "run_attempt", "source_commit", "version", "tag"):
        require(release[key] == subset[key], f"staging identity differs: {key}")
    require({p.name for p in assets.iterdir()} == set(files) | {seal.name}, "release inventory")
    require({p.name for p in dist.iterdir()} == set(subset["files"]), "PyPI inventory")
    for name, entry in files.items():
        path = assets / name
        require(digest(path) == entry["sha256"] and path.stat().st_size == entry["size"], name)
        print(entry["sha256"], name)
    for name, entry in subset["files"].items():
        require(entry == files[name] and digest(dist / name) == entry["sha256"], name)


def exercise(wheel: Path, version: str) -> None:
    env = dict(
        os.environ, OPENLBM_RUN_BENCHMARKS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2"
    )
    env.pop("OPENLBM_LIB", None)
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # Copy only the tests and their helpers. conftest adds ../python to sys.path.
        for folder, names in {
            "tests": ("conftest.py", "_native_helpers.py", "test_physics.py"),
            "benchmarks": ("synthetic_atmosphere.py",),
        }.items():
            (work / folder).mkdir()
            for name in names:
                shutil.copyfile(ROOT / folder / name, work / folder / name)
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True, cwd=work, env=env)
        python = work / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args: str) -> None:
            subprocess.run([str(python), "-I", *args], check=True, cwd=work, env=env)

        run("-m", "pip", "install", "--only-binary=:all:", f"{wheel}[aim]", "pytest")
        run("-m", "pip", "check")
        args = ("--wheel", str(wheel), "--expected-version", version)
        run(str(SCRIPTS / "verify_installed_wheel_io.py"), *args)
        run(str(SCRIPTS / "verify_installed_wheel_aim.py"), "--mode", "aim", *args)
        run(
            "-m",
            "pytest",
            "-v",
            "--durations=10",
            *(f"tests/test_physics.py::{t}" for t in PHYSICS),
        )


def main() -> None:
    assets, pypi = Path("release-assets"), Path("pypi-staged")
    env = os.environ
    verify_staging(assets, pypi, env["APPROVAL_SHA256"], env["MANIFEST_SHA256"])
    version = env["VERSION"]
    wheel = pypi / "dist" / f"openlbm-{version}-py3-none-{env['WHEEL_TAG']}.whl"
    exercise(wheel.resolve(strict=True), version)


if __name__ == "__main__":
    main()
