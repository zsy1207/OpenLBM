"""Setuptools build hook to compile and bundle libopenlbm.so via Makefile."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_ext import build_ext


class BinaryDistribution(Distribution):
    """Mark the distribution as containing native binaries for platform-tagged wheels."""

    def has_ext_modules(self) -> bool:
        return True


class BuildOpenLBMExt(build_ext):
    """Build libopenlbm.so using the project Makefile and bundle it in openlbm."""

    def initialize_options(self) -> None:
        super().initialize_options()
        self._built_outputs: list[str] = []

    def run(self) -> None:
        project_root = Path(__file__).resolve().parent
        makefile = project_root / "Makefile"
        if not makefile.is_file():
            raise RuntimeError(
                f"Cannot build libopenlbm.so: Makefile not found at {makefile}."
            )

        if shutil.which("make") is None:
            raise RuntimeError(
                "Cannot build libopenlbm.so: required build tool 'make' was not found on PATH. "
                "Install GNU Make (e.g. `sudo apt-get install -y make`) and retry."
            )

        cxx_env = os.environ.get("CXX", "g++")
        cxx_parts = shlex.split(cxx_env)
        cxx_bin = cxx_parts[0] if cxx_parts else "g++"
        if shutil.which(cxx_bin) is None:
            raise RuntimeError(
                f"Cannot build libopenlbm.so: C++ compiler '{cxx_bin}' (from CXX={cxx_env!r}) "
                "was not found on PATH. Install a C++20 compiler such as g++ "
                "(e.g. `sudo apt-get install -y g++`) and retry."
            )

        result = subprocess.run(
            ["make"],
            cwd=str(project_root),
            env=os.environ.copy(),
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to build libopenlbm.so via 'make' (exit code {result.returncode}). "
                "Ensure GNU Make and a C++20 compiler with OpenMP support (e.g. g++) are "
                "available, and inspect the compiler output above."
            )

        built_lib = project_root / "build" / "libopenlbm.so"
        if not built_lib.is_file():
            raise RuntimeError(
                f"Build succeeded but expected shared library was not found at {built_lib}."
            )

        if not self.inplace and self.build_lib:
            dest = Path(self.build_lib) / "openlbm" / "libopenlbm.so"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_lib, dest)
            self._built_outputs.append(str(dest))

    def get_outputs(self) -> list[str]:
        return list(self._built_outputs)


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_ext": BuildOpenLBMExt},
)
