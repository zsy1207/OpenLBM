"""Configure-only regression tests for CMake test-target warning and Werror flags."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from _native_helpers import REPO_ROOT, configure_cmake

_EXPECTED_TEST_TARGETS = {
    "cpp_grid_validation_test",
    "cpp_api_compat_test_static",
    "c_abi_v01_compat_test",
    "c_abi_size_neg_test",
    "cpp_slab_basis_test",
    "cpp_harmonic_ritz_test",
    "cpp_split_dense_test",
}


def _read_cmake_compiler_info(build_dir: Path, lang: str) -> tuple[str, str]:
    """Return ``(compiler_id, simulate_id)`` recorded by CMake for ``lang`` (``C`` or ``CXX``)."""
    matches = sorted((build_dir / "CMakeFiles").glob(f"*/CMake{lang}Compiler.cmake"))
    assert matches, f"CMake{lang}Compiler.cmake not found under {build_dir / 'CMakeFiles'}"
    text = matches[-1].read_text(encoding="utf-8")

    id_match = re.search(rf'set\(CMAKE_{lang}_COMPILER_ID\s+"([^"]*)"\)', text)
    sim_match = re.search(rf'set\(CMAKE_{lang}_SIMULATE_ID\s+"([^"]*)"\)', text)
    compiler_id = id_match.group(1) if id_match else ""
    simulate_id = sim_match.group(1) if sim_match else ""
    return compiler_id, simulate_id


def _load_executable_compile_groups(build_dir: Path) -> dict[str, list[tuple[str, list[str]]]]:
    """Parse CMake File API ``codemodel-v2`` and return ``{target: [(lang, flags), ...]}``."""
    reply_dir = build_dir / ".cmake" / "api" / "v1" / "reply"
    indices = sorted(reply_dir.glob("index-*.json"))
    assert indices, f"CMake File API index not found under {reply_dir}"

    index_data = json.loads(indices[-1].read_text(encoding="utf-8"))
    codemodel_entry = next(
        (
            obj
            for obj in index_data.get("objects", [])
            if obj.get("kind") == "codemodel" and obj.get("version", {}).get("major") == 2
        ),
        None,
    )
    assert codemodel_entry is not None, f"codemodel-v2 reply missing from {indices[-1]}"

    codemodel = json.loads((reply_dir / codemodel_entry["jsonFile"]).read_text(encoding="utf-8"))
    configs = codemodel.get("configurations", [])
    assert configs, "No configurations found in codemodel-v2"
    config = next((cfg for cfg in configs if cfg.get("name") == "Release"), configs[0])

    executables: dict[str, list[tuple[str, list[str]]]] = {}
    for target_ref in config.get("targets", []):
        target_data = json.loads((reply_dir / target_ref["jsonFile"]).read_text(encoding="utf-8"))
        if target_data.get("type") != "EXECUTABLE":
            continue
        groups: list[tuple[str, list[str]]] = []
        for group in target_data.get("compileGroups", []):
            language = group.get("language", "")
            flags = [
                token
                for fragment in group.get("compileCommandFragments", [])
                for token in fragment.get("fragment", "").split()
            ]
            groups.append((language, flags))
        executables[target_data["name"]] = groups
    return executables


@pytest.mark.parametrize("werror", [False, True])
def test_cmake_test_targets_respect_openlbm_werror(tmp_path: Path, werror: bool) -> None:
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is required to inspect CMake test warning flags")

    build_dir = tmp_path / f"build-werror-{'on' if werror else 'off'}"
    query_dir = build_dir / ".cmake" / "api" / "v1" / "query"
    query_dir.mkdir(parents=True)
    (query_dir / "codemodel-v2").touch()

    configure_cmake(
        cmake,
        REPO_ROOT,
        build_dir,
        "-DSKBUILD=OFF",
        "-DBUILD_TESTING=ON",
        "-DOPENLBM_BUILD_STATIC=ON",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DOPENLBM_WERROR={'ON' if werror else 'OFF'}",
    )

    compiler_info = {lang: _read_cmake_compiler_info(build_dir, lang) for lang in ("C", "CXX")}
    is_msvc = any(
        comp_id == "MSVC" or sim_id == "MSVC" for comp_id, sim_id in compiler_info.values()
    )

    executables = _load_executable_compile_groups(build_dir)
    missing = _EXPECTED_TEST_TARGETS - executables.keys()
    assert not missing, f"Expected test targets missing from codemodel-v2: {sorted(missing)}"

    checked_groups = 0
    for target_name, groups in sorted(executables.items()):
        assert groups, f"Executable test target '{target_name}' has no compileGroups"
        for language, flags in groups:
            assert language in {"C", "CXX"}, (
                f"Unexpected language {language!r} on target '{target_name}'"
            )
            comp_id, _ = compiler_info[language]
            if is_msvc:
                baseline_flags = ("/W4",)
                werror_flag = "/WX"
            elif comp_id == "GNU" or "Clang" in comp_id:
                baseline_flags = ("-Wall", "-Wextra")
                werror_flag = "-Werror"
            else:
                continue

            checked_groups += 1
            for flag in baseline_flags:
                assert flag in flags, (
                    f"Target '{target_name}' ({language}) missing baseline flag {flag!r}: {flags}"
                )
            if werror:
                assert werror_flag in flags, (
                    f"Target '{target_name}' ({language}) missing {werror_flag!r} "
                    f"with OPENLBM_WERROR=ON: {flags}"
                )
            else:
                assert werror_flag not in flags, (
                    f"Target '{target_name}' ({language}) unexpectedly has {werror_flag!r} "
                    f"with OPENLBM_WERROR=OFF: {flags}"
                )

    if checked_groups == 0:
        pytest.skip(f"Unsupported compiler family for warning flag check: {compiler_info}")
