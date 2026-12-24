"""Shared wheel archive inspection and isolated venv smoke-test runner for CI."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

WHEEL_GLOB = "openlbm-*-py3-none-*.whl"

SMOKE_CODE = (
    "import importlib.metadata, sys, numpy as np, openlbm\n"
    "label = sys.argv[1]\n"
    "metadata_version = importlib.metadata.version('openlbm')\n"
    "with openlbm.DryLBM(truncation=7, nlev=5) as m:\n"
    "    assert metadata_version == openlbm.__version__ == m.version, (\n"
    "        metadata_version, openlbm.__version__, m.version\n"
    "    )\n"
    "    q = np.zeros((m.nlev, m.nlat, m.nlon))\n"
    "    q[2] = 1e-5 * np.exp(-0.5 * (m.lat[:, None] / 15.0) ** 2)\n"
    "    res = m.solve_steady(forcing_T=q, tol=1e-8, max_iter=100)\n"
    "    assert res['info'].converged\n"
    "    print(f'{label} smoke test passed:', metadata_version, openlbm.__version__, m.version)\n"
)


def expected_shared_library(platform: str | None = None) -> str:
    """Return the expected bundled shared library path inside the wheel."""
    target_platform = sys.platform if platform is None else platform
    return "openlbm/openlbm.dll" if target_platform == "win32" else "openlbm/libopenlbm.so"


def find_wheel(wheel_dir: Path) -> Path:
    """Resolve wheel_dir and return the single matching OpenLBM wheel."""
    resolved_dir = Path(wheel_dir).resolve()
    wheels = sorted(resolved_dir.glob(WHEEL_GLOB))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected 1 py3-none wheel in {resolved_dir}, found {wheels}")
    return wheels[0]


def check_wheel_contents(
    wheel: Path,
    platform: str | None = None,
    *,
    check_delvewheel: bool = False,
) -> None:
    """Verify that the wheel archive contains the expected native shared library.

    When ``check_delvewheel`` is True on Windows (``win32``), also verifies that
    delvewheel bundled a name-mangled ``vcomp140-<hex>.dll`` under
    ``openlbm.libs/`` and injected its DLL loader patch into
    ``openlbm/__init__.py``.
    """
    target_platform = sys.platform if platform is None else platform
    expected_lib = expected_shared_library(target_platform)
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        init_source = (
            zf.read("openlbm/__init__.py").decode("utf-8")
            if check_delvewheel and target_platform == "win32" and "openlbm/__init__.py" in names
            else ""
        )
    if expected_lib not in names:
        raise RuntimeError(f"Missing {expected_lib} in {wheel}: {names}")
    if check_delvewheel and target_platform == "win32":
        bundled_vcomp = [
            name
            for name in names
            if name.startswith("openlbm.libs/")
            and re.fullmatch(r"vcomp140-[0-9a-f]+\.dll", Path(name).name.lower())
        ]
        if not bundled_vcomp:
            raise RuntimeError(
                f"Missing bundled name-mangled vcomp140-*.dll in openlbm.libs/ of {wheel}: {names}"
            )
        if "# start delvewheel patch" not in init_source:
            raise RuntimeError(
                f"Missing delvewheel DLL loader patch in openlbm/__init__.py of {wheel}"
            )


def clean_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment with PYTHONPATH stripped case-insensitively."""
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items() if k.upper() != "PYTHONPATH"}


def verify_wheel(
    wheel_dir: Path,
    label: str = "Wheel",
    *,
    check_delvewheel: bool = False,
) -> None:
    """Inspect a built OpenLBM wheel and smoke-test it inside an isolated venv."""
    wheel = find_wheel(wheel_dir)
    check_wheel_contents(wheel, check_delvewheel=check_delvewheel)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        venv_dir = tmp_dir / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

        is_windows = sys.platform == "win32"
        bin_dir = venv_dir / ("Scripts" if is_windows else "bin")
        venv_python = bin_dir / ("python.exe" if is_windows else "python")
        venv_cli = bin_dir / ("openlbm.exe" if is_windows else "openlbm")

        env = clean_env()
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
            env=env,
        )
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", str(wheel)],
            check=True,
            env=env,
        )
        subprocess.run(
            [str(venv_python), "-c", SMOKE_CODE, label],
            cwd=tmp_dir,
            check=True,
            env=env,
        )
        subprocess.run([str(venv_cli), "--help"], cwd=tmp_dir, check=True, env=env)
        subprocess.run(
            [str(venv_cli), "info", "-T", "7", "-L", "5"],
            cwd=tmp_dir,
            check=True,
            env=env,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for wheel smoke testing."""
    parser = argparse.ArgumentParser(
        description=(
            "Inspect and smoke-test a built OpenLBM wheel in an isolated virtual environment."
        )
    )
    parser.add_argument(
        "--wheel-dir",
        type=Path,
        required=True,
        help="Directory containing the built openlbm-*-py3-none-*.whl artifact.",
    )
    parser.add_argument(
        "--label",
        default="Wheel",
        help="Label printed in the smoke-test pass message (default: Wheel).",
    )
    parser.add_argument(
        "--check-delvewheel",
        action="store_true",
        help=(
            "On Windows, also verify delvewheel bundled vcomp140-*.dll "
            "and patched openlbm/__init__.py."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    verify_wheel(args.wheel_dir, label=args.label, check_delvewheel=args.check_delvewheel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
