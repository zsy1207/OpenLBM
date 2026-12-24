"""Setuptools build hook that compiles and bundles the C++20 openlbm shared library via CMake."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


def _library_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("openlbm.dll", "libopenlbm.dll")
    if sys.platform == "darwin":
        return ("libopenlbm.dylib",)
    return ("libopenlbm.so",)


class BinaryDistribution(Distribution):
    """Mark wheels as platform-specific because they bundle the native openlbm library."""

    def has_ext_modules(self) -> bool:
        return True


class CMakeBuildPy(build_py):
    """Build the C++20 openlbm shared library with CMake and place it inside the openlbm package."""

    def run(self) -> None:
        super().run()
        if os.environ.get("OPENLBM_SKIP_CMAKE_BUILD") == "1":
            return

        repo_root = Path(__file__).resolve().parent
        build_cmd = self.get_finalized_command("build")
        build_temp = Path(build_cmd.build_temp).resolve() / "cmake_openlbm"
        build_temp.mkdir(parents=True, exist_ok=True)

        cfg = "Release"
        cmake_args = [
            "cmake",
            "-S",
            str(repo_root),
            "-B",
            str(build_temp),
            f"-DCMAKE_BUILD_TYPE={cfg}",
        ]
        build_args = [
            "cmake",
            "--build",
            str(build_temp),
            "--config",
            cfg,
            "--parallel",
        ]

        subprocess.run(cmake_args, check=True)
        subprocess.run(build_args, check=True)

        lib_names = _library_names()
        built_lib: Path | None = None
        for search_dir in (build_temp, build_temp / cfg):
            for name in lib_names:
                candidate = search_dir / name
                if candidate.exists():
                    built_lib = candidate
                    break
            if built_lib is not None:
                break

        if built_lib is None:
            raise RuntimeError(
                f"CMake build succeeded but none of {lib_names} was found under {build_temp}"
            )

        if getattr(self, "editable_mode", False):
            dest_dir = repo_root / "python" / "openlbm"
        else:
            dest_dir = Path(self.build_lib).resolve() / "openlbm"
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_lib, dest_dir / built_lib.name)


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": CMakeBuildPy},
)
