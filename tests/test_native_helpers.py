"""Unit tests for inline C++20 harness helpers in tests/_native_helpers.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from _native_helpers import compile_inline_cpp_harness, run_inline_cpp_harness


@pytest.mark.parametrize(
    ("available", "expected_compiler"),
    [
        (
            {"g++": "/usr/bin/g++", "clang++": "/usr/bin/clang++", "c++": "/usr/bin/c++"},
            "/usr/bin/g++",
        ),
        ({"clang++": "/usr/bin/clang++", "c++": "/usr/bin/c++"}, "/usr/bin/clang++"),
        ({"c++": "/usr/bin/c++"}, "/usr/bin/c++"),
    ],
)
def test_compile_inline_cpp_harness_fallback_order_when_cxx_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    available: dict[str, str],
    expected_compiler: str,
) -> None:
    """When CXX is unset, compiler discovery falls back through g++, clang++, then c++."""
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr("_native_helpers.shutil.which", available.get)

    compile_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        compile_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("_native_helpers.subprocess.run", fake_run)

    exe = compile_inline_cpp_harness(
        "compiler_fallback_test",
        "int main() { return 0; }\n",
        tmp_path,
        link_openlbm=False,
    )
    assert exe == tmp_path / "compiler_fallback_test"
    assert len(compile_cmds) == 1
    assert compile_cmds[0][0] == expected_compiler
    assert "-std=c++20" in compile_cmds[0]


def test_compile_inline_cpp_harness_empty_cxx_uses_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty/whitespace CXX value falls back through g++, clang++, then c++."""
    monkeypatch.setenv("CXX", "   ")
    monkeypatch.setattr(
        "_native_helpers.shutil.which",
        lambda name: "/usr/bin/clang++" if name == "clang++" else None,
    )

    compile_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        compile_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("_native_helpers.subprocess.run", fake_run)

    compile_inline_cpp_harness(
        "empty_cxx_fallback_test",
        "int main() { return 0; }\n",
        tmp_path,
        link_openlbm=False,
    )
    assert len(compile_cmds) == 1
    assert compile_cmds[0][0] == "/usr/bin/clang++"


def test_compile_inline_cpp_harness_skips_when_no_fallback_compiler_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When CXX is unset and none of g++, clang++, or c++ are on PATH, skip cleanly."""
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr("_native_helpers.shutil.which", lambda _name: None)

    with pytest.raises(pytest.skip.Exception, match=r"g\+\+.*clang\+\+.*c\+\+"):
        compile_inline_cpp_harness(
            "missing_all_compilers_test",
            "int main() { return 0; }\n",
            tmp_path,
            link_openlbm=False,
        )


def test_compile_inline_cpp_harness_respects_explicit_cxx_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit CXX is honored directly and skips if unavailable instead of falling back."""
    available = {"g++": "/usr/bin/g++", "clang++": "/usr/bin/clang++", "c++": "/usr/bin/c++"}
    monkeypatch.setattr("_native_helpers.shutil.which", available.get)

    compile_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        compile_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("_native_helpers.subprocess.run", fake_run)

    # Explicit CXX overrides g++ preference.
    monkeypatch.setenv("CXX", "clang++")
    compile_inline_cpp_harness(
        "explicit_cxx_test",
        "int main() { return 0; }\n",
        tmp_path,
        link_openlbm=False,
    )
    assert len(compile_cmds) == 1
    assert compile_cmds[0][0] == "/usr/bin/clang++"

    # Missing explicit CXX skips rather than falling back to g++/clang++/c++.
    compile_cmds.clear()
    monkeypatch.setenv("CXX", "missing-cxx")
    with pytest.raises(pytest.skip.Exception, match="missing-cxx"):
        compile_inline_cpp_harness(
            "missing_explicit_cxx_test",
            "int main() { return 0; }\n",
            tmp_path,
            link_openlbm=False,
        )
    assert compile_cmds == []


def test_run_inline_cpp_harness_uses_clang_fallback_when_gxx_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_inline_cpp_harness does not skip in clang-only environments when CXX is unset."""
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(
        "_native_helpers.shutil.which",
        lambda name: "/usr/bin/clang++" if name == "clang++" else None,
    )

    compile_cmds: list[list[str]] = []
    executed: list[Path] = []

    def fake_subprocess_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        compile_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_run_native(
        exe_path: Path, *, env_overrides: object = None, timeout: float = 30
    ) -> subprocess.CompletedProcess[str]:
        executed.append(exe_path)
        return subprocess.CompletedProcess([str(exe_path)], 0, stdout="OK\n", stderr="")

    monkeypatch.setattr("_native_helpers.subprocess.run", fake_subprocess_run)
    monkeypatch.setattr("_native_helpers.run_native_binary", fake_run_native)

    run = run_inline_cpp_harness(
        "clang_only_run_test",
        "int main() { return 0; }\n",
        tmp_path,
        link_openlbm=False,
        expected_stdout="OK",
    )
    assert run.returncode == 0
    assert compile_cmds[0][0] == "/usr/bin/clang++"
    assert executed == [tmp_path / "clang_only_run_test"]


def test_compile_inline_cpp_harness_warnings_as_errors_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """warnings_as_errors controls whether -Wall -Wextra -Werror are added."""
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(
        "_native_helpers.shutil.which", lambda name: "/usr/bin/g++" if name == "g++" else None
    )

    compile_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        compile_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("_native_helpers.subprocess.run", fake_run)

    compile_inline_cpp_harness(
        "werror_enabled",
        "int main() { return 0; }\n",
        tmp_path,
        link_openlbm=False,
    )
    compile_inline_cpp_harness(
        "werror_disabled",
        "int main() { return 0; }\n",
        tmp_path,
        warnings_as_errors=False,
        link_openlbm=False,
    )
    assert {"-Wall", "-Wextra", "-Werror"}.issubset(compile_cmds[0])
    assert not ({"-Wall", "-Wextra", "-Werror"} & set(compile_cmds[1]))
