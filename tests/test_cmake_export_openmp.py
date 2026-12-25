"""Configure-only checks of actual generated shared/static installed CMake exports."""

from __future__ import annotations

import re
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


@pytest.mark.parametrize("with_static", [False, True])
@pytest.mark.parametrize("language", ["C", "CXX"])
def test_cmake_config_exports_only_required_openmp_dependency(
    tmp_path: Path, with_static: bool, language: str
) -> None:
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to test installed package exports")

    build = tmp_path / "configure-openlbm"
    # Generate the real package config and target export without building it.
    _configure(
        cmake,
        REPO_ROOT,
        build,
        "-DSKBUILD=OFF",
        "-DBUILD_TESTING=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        f"-DOPENLBM_BUILD_STATIC={'ON' if with_static else 'OFF'}",
    )
    prefix = tmp_path / "synthetic-prefix"
    package_dir = prefix / "lib" / "cmake" / "openlbm"
    package_dir.mkdir(parents=True)
    (prefix / "include").mkdir()
    shutil.copyfile(
        build / "generated" / "openlbmConfig.cmake", package_dir / "openlbmConfig.cmake"
    )
    exports = list((build / "CMakeFiles" / "Export").glob("*/openlbmTargets.cmake"))
    assert len(exports) == 1, exports
    for export in exports[0].parent.glob("openlbmTargets*.cmake"):
        shutil.copyfile(export, package_dir / export.name)
        if export.name == "openlbmTargets.cmake":
            continue
        # Imported files must exist for find_package, but this configure-only
        # probe never loads or links them. Create empty placeholder artifacts
        # at the exact paths declared by the actual generated export.
        for rel in re.findall(
            r'\$\{_IMPORT_PREFIX\}/([^"\n;]+)', export.read_text(encoding="utf-8")
        ):
            target = prefix / rel
            assert target.resolve().is_relative_to(prefix.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()

    consumer = tmp_path / "consumer"
    consumer.mkdir()
    modules = consumer / "modules"
    modules.mkdir()
    (modules / "FindOpenMP.cmake").write_text(
        """if(NOT "${OpenMP_FIND_COMPONENTS}" STREQUAL "CXX")
    message(FATAL_ERROR "Static consumers should find only OpenMP CXX")
endif()
set(OpenMP_FOUND TRUE)
set(OpenMP_CXX_FOUND TRUE)
add_library(OpenMP::OpenMP_CXX INTERFACE IMPORTED)
""",
        encoding="utf-8",
    )
    (consumer / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.18)
project(export_probe LANGUAGES ${CONSUMER_LANGUAGE})
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/modules")
if(NOT EXPECT_OPENMP)
    set(CMAKE_DISABLE_FIND_PACKAGE_OpenMP TRUE)
endif()
find_package(openlbm CONFIG REQUIRED PATHS "${PACKAGE_DIR}" NO_DEFAULT_PATH)
if(NOT TARGET openlbm::openlbm)
    message(FATAL_ERROR "Shared target missing")
endif()
get_target_property(shared_deps openlbm::openlbm INTERFACE_LINK_LIBRARIES)
if("${shared_deps}" MATCHES "OpenMP")
    message(FATAL_ERROR "Shared target should not export private OpenMP")
endif()
if(EXPECT_STATIC)
    if(NOT TARGET openlbm::openlbm_static)
        message(FATAL_ERROR "Static target missing")
    endif()
    get_target_property(static_deps openlbm::openlbm_static INTERFACE_LINK_LIBRARIES)
    if(NOT "OpenMP::OpenMP_CXX" IN_LIST static_deps)
        message(FATAL_ERROR "Static target lost its public OpenMP CXX dependency")
    endif()
else()
    if(TARGET openlbm::openlbm_static)
        message(FATAL_ERROR "Shared-only package unexpectedly imports static target")
    endif()
endif()
if(EXPECT_OPENMP)
    if(NOT TARGET OpenMP::OpenMP_CXX)
        message(FATAL_ERROR "Static CXX consumer missing OpenMP CXX dependency")
    endif()
elseif(TARGET OpenMP::OpenMP_CXX)
    message(FATAL_ERROR "Shared-only or C-only consumer imported OpenMP CXX")
endif()
""",
        encoding="utf-8",
    )
    _configure(
        cmake,
        consumer,
        tmp_path / "configure-consumer",
        f"-DPACKAGE_DIR={package_dir}",
        f"-DEXPECT_STATIC={'ON' if with_static else 'OFF'}",
        f"-DCONSUMER_LANGUAGE={language}",
        f"-DEXPECT_OPENMP={'ON' if with_static and language == 'CXX' else 'OFF'}",
    )
