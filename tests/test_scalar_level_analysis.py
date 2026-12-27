"""Scalar analysis must not mix independent levels, including partial batches."""

import numpy as np
import pytest
from openlbm import DryLBM


@pytest.mark.parametrize(("nlat", "nlon"), [(32, 64), (34, 64), (136, 64)])
def test_scalar_analysis_preserves_each_level_scale(nlat: int, nlon: int) -> None:
    # Exercise complete packed rows, a non-multiple-of-four half-latitude count,
    # and a legal latitude count larger than the longitude scratch capacity.
    with DryLBM(truncation=15, nlev=11, nlat=nlat, nlon=nlon, num_threads=1) as model:
        rng = np.random.default_rng(7421)
        grid = rng.standard_normal((model.nlev, nlat, nlon))
        # Distinct level order, zero lanes, opposite signs and a huge scale
        # disparity make an accidental cross-lane read observable in the weak lanes.
        scales = np.array([2**40, 0, -1, 2.0**-40, 1, -(2**40), 0, -3, 2, 0, 0.25])
        grid *= scales[:, None, None]
        spec = model.grid_to_spec_3d(grid)
        for level, scale in enumerate(scales):
            if scale == 0:
                assert np.count_nonzero(spec[level]) == 0
            else:
                reference = model.grid_to_spec_2d(grid[level])
                assert np.max(np.abs(spec[level] - reference)) <= 1e-13 * np.max(np.abs(reference))
        np.testing.assert_array_equal(spec, model.grid_to_spec_3d(grid))


def test_scalar_panel_compiler_configuration_gates(tmp_path) -> None:
    """Packed exact-order AVX2 analysis no longer depends on the GCC 14-only macro gate."""
    import json
    import os
    import platform
    import shutil
    import subprocess
    from pathlib import Path

    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("run this compile-command check on Linux x86-64")
    cmake = shutil.which("cmake")
    if cmake is None or shutil.which("ninja") is None:
        pytest.skip("CMake and Ninja are required to inspect actual compile commands")
    root = Path(__file__).resolve().parents[1]
    gate = "OPENLBM_GCC14_CANONICAL_SCALAR"
    env = {**os.environ, "CXXFLAGS": ""}
    for key in ("CMAKE_TOOLCHAIN_FILE", "CMAKE_CXX_COMPILER_LAUNCHER"):
        env.pop(key, None)

    build = tmp_path / "canonical"
    subprocess.run(
        [
            cmake,
            "-S",
            str(root),
            "-B",
            str(build),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=OFF",
            "-DOPENLBM_BUILD_STATIC=ON",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            "-DCMAKE_CXX_FLAGS=",
            "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    assert commands
    assert all(gate not in cmd["command"] for cmd in commands)
    spectral = [c["command"] for c in commands if c["file"].endswith("spectral_kernels_avx2.cpp")]
    assert spectral
    assert all("-mavx2" in cmd and "-mfma" in cmd for cmd in spectral)
