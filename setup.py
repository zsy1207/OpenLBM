"""Setuptools build hook to compile and bundle libopenlbm.so via Makefile."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_ext import build_ext


def _default_wheel_arch_flags(machine: str | None = None) -> str:
    """Return the documented portable CPU baseline flags for non-editable builds."""
    arch = (machine or platform.machine()).lower()
    if arch in ("x86_64", "amd64"):
        return "-march=x86-64"
    if arch in ("aarch64", "arm64"):
        return "-march=armv8-a"
    return "-mtune=generic"


def _native_build_key(cxx_env: str, cxx_resolved: str, arch_flags: str, machine: str) -> str:
    """Compute a deterministic hash key for compiler and architecture flags."""
    payload = json.dumps(
        {
            "cxx": cxx_env,
            "cxx_resolved": cxx_resolved,
            "arch_flags": arch_flags,
            "machine": machine,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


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
        cxx_resolved = shutil.which(cxx_bin)
        if cxx_resolved is None:
            raise RuntimeError(
                f"Cannot build libopenlbm.so: C++ compiler '{cxx_bin}' (from CXX={cxx_env!r}) "
                "was not found on PATH. Install a C++20 compiler such as g++ "
                "(e.g. `sudo apt-get install -y g++`) and retry."
            )

        build_env = os.environ.copy()
        make_cmd = ["make"]

        if self.inplace:
            native_build_dir = project_root / "build"
        else:
            machine = platform.machine()
            arch_flags = build_env.get("ARCH_FLAGS", "").strip()
            if not arch_flags:
                arch_flags = _default_wheel_arch_flags(machine)
            build_env["ARCH_FLAGS"] = arch_flags
            build_env["CXX"] = cxx_env

            build_key = _native_build_key(cxx_env, cxx_resolved, arch_flags, machine)
            if self.build_temp:
                build_temp = Path(self.build_temp)
                if not build_temp.is_absolute():
                    build_temp = project_root / build_temp
            else:
                build_temp = project_root / "build" / "temp"

            native_build_dir = build_temp.resolve() / f"openlbm-native-{build_key}"
            if self.force and native_build_dir.exists():
                shutil.rmtree(native_build_dir)
            try:
                make_build_dir = str(native_build_dir.relative_to(project_root))
            except ValueError:
                make_build_dir = str(native_build_dir)
            make_cmd.append(f"BUILD_DIR={make_build_dir}")

        result = subprocess.run(
            make_cmd,
            cwd=str(project_root),
            env=build_env,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to build libopenlbm.so via {shlex.join(make_cmd)!r} "
                f"(exit code {result.returncode}). Ensure GNU Make and a C++20 compiler with "
                "OpenMP support (e.g. g++) are available, and inspect the compiler output above."
            )

        built_lib = native_build_dir / "libopenlbm.so"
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
