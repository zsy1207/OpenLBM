"""Configure-only checks of the CMake package version advertised to consumers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _configure(cmake: str, src: Path, build: Path, *args: str) -> None:
    proc = subprocess.run(
        [cmake, "-S", str(src), "-B", str(build), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CMake configure failed:\n{proc.stdout}\n{proc.stderr}"


def test_cmake_package_version_compatibility(tmp_path: Path) -> None:
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to test generated package versions")

    consumer = tmp_path / "consumer"
    consumer.mkdir()
    (consumer / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.18)
project(version_probe LANGUAGES NONE)
find_package(openlbm ${REQUEST_VERSION} CONFIG QUIET PATHS "${PACKAGE_DIR}" NO_DEFAULT_PATH)
if(EXPECT_FOUND)
    if(NOT openlbm_FOUND OR NOT openlbm_VERSION STREQUAL INSTALLED_VERSION)
        message(FATAL_ERROR "Expected ${INSTALLED_VERSION} to satisfy ${REQUEST_VERSION}")
    endif()
else()
    if(openlbm_FOUND OR NOT INSTALLED_VERSION IN_LIST openlbm_CONSIDERED_VERSIONS)
        message(FATAL_ERROR "Incorrect compatibility decision: ${INSTALLED_VERSION} for ${REQUEST_VERSION}: ${openlbm_CONSIDERED_VERSIONS}")
    endif()
endif()
""",
        encoding="utf-8",
    )
    # Configure the actual project with synthetic version metadata, but do not
    # build or install native code. Probe its generated version file directly.
    build = tmp_path / "configure-openlbm"
    cases = {
        "0.2.3": [("0.2.0", True), ("0.1.9", False), ("0.3.0", False)],
        "1.2.3": [("1.1.0", True), ("1.2.3", True), ("2.0.0", False)],
    }
    for installed, requests in cases.items():
        _configure(
            cmake,
            REPO_ROOT,
            build,
            "-DSKBUILD=OFF",
            "-DBUILD_TESTING=OFF",
            "-DOPENLBM_BUILD_STATIC=OFF",
            f"-DSKBUILD_PROJECT_VERSION={installed}",
        )
        pkg_dir = tmp_path / f"package-{installed}"
        pkg_dir.mkdir()
        shutil.copyfile(
            build / "generated" / "openlbmConfigVersion.cmake",
            pkg_dir / "openlbmConfigVersion.cmake",
        )
        # A minimal config isolates version compatibility from dependency/link
        # behavior; the actual version file is unchanged.
        (pkg_dir / "openlbmConfig.cmake").write_text("# version probe only\n", encoding="utf-8")
        for i, (request, accepted) in enumerate(requests):
            _configure(
                cmake,
                consumer,
                tmp_path / f"request-{installed}-{i}",
                f"-DPACKAGE_DIR={pkg_dir}",
                f"-DINSTALLED_VERSION={installed}",
                f"-DREQUEST_VERSION={request}",
                f"-DEXPECT_FOUND={'ON' if accepted else 'OFF'}",
            )
