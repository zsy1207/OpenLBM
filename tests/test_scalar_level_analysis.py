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
    """Only the canonical GNU 14 Release AVX2 TU may select the packed reduction."""
    import json
    import os
    import platform
    import re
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
    # These temporary builds probe stock and deliberately customized configurations,
    # not an invoking packager's ambient cross toolchain or compiler launcher.
    for key in ("CMAKE_TOOLCHAIN_FILE", "CMAKE_CXX_COMPILER_LAUNCHER"):
        env.pop(key, None)

    def configure(name, args=(), generator="Ninja"):
        build = tmp_path / name
        subprocess.run(
            [
                cmake,
                "-S",
                str(root),
                "-B",
                str(build),
                "-G",
                generator,
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_TESTING=OFF",
                "-DOPENLBM_BUILD_STATIC=ON",
                "-DOPENLBM_NATIVE_ARCH=OFF",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                "-DCMAKE_CXX_FLAGS=",
                "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG",
                *args,
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
        assert all(
            gate not in cmd["command"]
            for cmd in commands
            if not cmd["file"].endswith("spectral_kernels_avx2.cpp")
        )
        spectral = [
            c["command"] for c in commands if c["file"].endswith("spectral_kernels_avx2.cpp")
        ]
        assert spectral
        return build, spectral

    build, canonical = configure("canonical")
    info = next((build / "CMakeFiles").glob("*/CMakeCXXCompiler.cmake")).read_text(encoding="utf-8")
    gcc14 = 'set(CMAKE_CXX_COMPILER_ID "GNU")' in info and bool(
        re.search(r'set\(CMAKE_CXX_COMPILER_VERSION "14\.', info)
    )
    assert all((gate in cmd) == gcc14 for cmd in canonical)
    for name, args in (
        ("override-o2", ["-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG"]),
        ("extra-global", ["-DCMAKE_CXX_FLAGS=-fno-tree-vectorize"]),
        ("debug", ["-DCMAKE_BUILD_TYPE=Debug"]),
        ("unknown-launcher", ["-DCMAKE_CXX_COMPILER_LAUNCHER=unverified-wrapper"]),
    ):
        _, commands = configure(name, args)
        assert all(gate not in cmd for cmd in commands)
    # Late-added target flags/options must be respected as well, independently of
    # the ordinary Release flags inspected at configuration time.
    version = subprocess.run(
        [cmake, "--version"], check=True, capture_output=True, text=True
    ).stdout
    match = re.search(r"cmake version (\d+)\.(\d+)", version)
    if match and tuple(map(int, match.groups())) >= (3, 19):
        hook = tmp_path / "target-options.cmake"
        hook.write_text(
            "cmake_language(DEFER CALL set_property TARGET openlbm APPEND_STRING "
            'PROPERTY COMPILE_FLAGS " -O2")\n'
            "cmake_language(DEFER CALL target_compile_options openlbm_static PRIVATE "
            "-fno-tree-vectorize)\n",
            encoding="utf-8",
        )
        _, commands = configure("target-overrides", [f"-DCMAKE_PROJECT_INCLUDE={hook}"])
        assert all(gate not in cmd for cmd in commands)
        # A deferred per-source option is not present on the target; in particular
        # this actual compile command ends in -O2 after the stock Release -O3.
        source_hook = tmp_path / "source-options.cmake"
        source_hook.write_text(
            "cmake_language(DEFER CALL set_property SOURCE cpp/src/spectral_kernels_avx2.cpp "
            'APPEND PROPERTY COMPILE_OPTIONS "-O2")\n',
            encoding="utf-8",
        )
        for key in ("CMAKE_PROJECT_INCLUDE", "CMAKE_PROJECT_openlbm_INCLUDE"):
            _, commands = configure(key, [f"-D{key}={source_hook}"])
            assert all(cmd.rfind("-O2") > cmd.find("-O3") >= 0 for cmd in commands)
            assert all(gate not in cmd for cmd in commands)
    _, commands = configure(
        "multi", ["-DCMAKE_CONFIGURATION_TYPES=Debug;Release"], "Ninja Multi-Config"
    )
    for cmd in commands:
        is_release = bool(re.search(r"(?:^|\s)-O3(?:\s|$)", cmd))
        assert (gate in cmd) == (gcc14 and is_release)
