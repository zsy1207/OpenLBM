"""Regression for valid workflow scalar quoting and tag-only production writes."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_all_workflows_yaml_and_release_gate():
    yaml = pytest.importorskip("yaml")
    workflows = Path(__file__).resolve().parents[1] / ".github/workflows"
    docs = {}
    for path in sorted(workflows.glob("*.yml")):
        source = path.read_text(encoding="utf-8")
        yaml.safe_load(source)  # catches malformed plain scalars, such as --only-binary=:all:
        docs[path.name] = yaml.load(
            source, Loader=yaml.BaseLoader
        )  # preserve the YAML 1.2 'on' key
        assert "on" in docs[path.name] and docs[path.name]["jobs"]
    assert {"ci.yml", "lint.yml", "release.yml"} <= docs.keys()
    proof_install = (
        "python -m pip install --no-deps --only-binary=:all: pefile==2024.8.26 capstone==5.0.9"
    )
    for doc in (docs["ci.yml"], docs["release.yml"]):
        steps = [step for job in doc["jobs"].values() for step in job.get("steps", [])]
        validators = [
            step for step in steps if step.get("name") == "Install Windows PE proof validator"
        ]
        assert validators and all(step.get("run") == proof_install for step in validators)
        compat = doc["jobs"]["manylinux2014"]
        assert any(
            step.get("run") == "bash .github/scripts/build_manylinux2014.sh dist/manylinux2014"
            for step in compat["steps"]
        )
    release = docs["release.yml"]
    assert "workflow_dispatch" in release["on"] and release["on"]["push"]["tags"] == ["v*.*.*"]
    jobs = release["jobs"]
    upload = next(
        step["with"]
        for step in jobs["manylinux2014"]["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    assert upload["path"] == "dist/manylinux2014/*.whl"
    stage = jobs["stage-release"]["steps"]
    assert any(
        step.get("uses", "").startswith("actions/download-artifact@")
        and step["with"] == {"name": upload["name"], "path": "release-assets"}
        for step in stage
    )
    assert any("--manylinux2014 --verify-only" in step.get("run", "") for step in stage)
    # pip and the native build tool both need to emit output for the audited release build.
    linux_wheel = next(
        step
        for step in jobs["build-wheels"]["steps"]
        if step["name"] == "Build Linux wheels with cibuildwheel"
    )
    assert linux_wheel["if"] == "runner.os == 'Linux'"
    assert linux_wheel["env"]["CIBW_BUILD_VERBOSITY"] == "1"
    assert linux_wheel["env"]["CIBW_CONFIG_SETTINGS_LINUX"] == "build.verbose=true"
    expected_gate = (
        "github.repository == 'zsy1207/OpenLBM' && "
        "github.event_name == 'push' && "
        "github.ref_type == 'tag' && "
        "github.ref == format('refs/tags/{0}', needs.verify-and-build.outputs.tag)"
    )
    for publisher in ("publish-release", "publish-pypi"):
        assert jobs[publisher]["if"] == expected_gate
    github_release = jobs["publish-release"]
    assert github_release["environment"] == {"name": "github-release"}
    assert github_release["permissions"] == {
        "contents": "write",
        "id-token": "write",
        "attestations": "write",
        "actions": "read",
    }
    assert "stage-release" in github_release["needs"]
    assert "verify-staged-wheels" in github_release["needs"]
    staged = jobs["verify-staged-wheels"]
    assert staged["needs"] == ["verify-and-build", "stage-release"]
    assert staged["permissions"] == {"contents": "read"}
    assert {m["platform"] for m in staged["strategy"]["matrix"]["include"]} == {
        "manylinux_2_17_x86_64.manylinux2014_x86_64",
        "manylinux_2_28_x86_64",
        "win_amd64",
    }
    acceptance = staged["steps"][-1]
    assert acceptance["run"] == "python .github/scripts/verify_staged_wheel.py"
    assert acceptance["env"]["APPROVAL_SHA256"] in staged["name"]
    assert (
        acceptance["env"]["APPROVAL_SHA256"]
        == "${{ needs.stage-release.outputs.release_approval_sha256 }}"
    )
    assert (
        acceptance["env"]["MANIFEST_SHA256"]
        == "${{ needs.stage-release.outputs.pypi_manifest_sha256 }}"
    )
    names = [step["name"] for step in github_release["steps"]]
    assert (
        names.index("Verify exact staged bytes and independent deployment approval")
        < names.index("Generate SLSA build provenance attestations")
        < names.index("Publish GitHub Release")
    )
    stage_job = jobs["stage-release"]
    assert stage_job["permissions"] == {"contents": "read", "actions": "read"}
    preflight = next(step for step in stage_job["steps"] if step.get("id") == "release-protection")
    assert preflight["if"] == (
        "github.repository == 'zsy1207/OpenLBM' && "
        "github.event_name == 'push' && github.ref_type == 'tag'"
    )
    seal = next(step for step in stage_job["steps"] if step.get("id") == "seal-release")
    assert stage_job["steps"].index(preflight) < stage_job["steps"].index(seal)
    assert (
        stage_job["outputs"]["release_approval_sha256"]
        == "${{ steps.seal-release.outputs.sha256 }}"
    )
    verifier = next(
        step
        for step in github_release["steps"]
        if "independent deployment approval" in step["name"]
    )
    assert (
        verifier["env"]["APPROVAL_SHA256"]
        == "${{ needs.stage-release.outputs.release_approval_sha256 }}"
    )
    pypi = jobs["publish-pypi"]
    assert pypi["needs"] == ["verify-and-build", "stage-release", "publish-release"]
    assert pypi["environment"]["name"] == "pypi"
    assert pypi["permissions"] == {"contents": "read", "id-token": "write"}
    assert len(pypi["steps"]) == 4
    download, verify, publish, legacy = pypi["steps"]
    assert download["uses"].startswith("actions/download-artifact@")
    subset_upload = next(
        s
        for s in jobs["stage-release"]["steps"]
        if s.get("name") == "Upload exact PyPI subset (no publication)"
    )
    assert download["with"]["name"] == subset_upload["with"]["name"]
    assert staged["steps"][-2]["with"] == download["with"]
    assert staged["steps"][-3]["with"] == github_release["steps"][0]["with"]
    assert download["with"]["path"] == "pypi-staged"
    assert (
        verify["env"]["MANIFEST_SHA256"]
        == "${{ needs.stage-release.outputs.pypi_manifest_sha256 }}"
    )
    assert publish["uses"] == "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
    assert publish["with"] == {
        "packages-dir": "pypi-staged/dist/",
        "verify-metadata": "true",
        "skip-existing": "false",
        "attestations": "true",
        "print-hash": "true",
    }
    assert not any("checkout@" in s.get("uses", "") or "secrets." in str(s) for s in pypi["steps"])
    assert legacy["uses"] == publish["uses"]
    assert legacy["with"] == {**publish["with"], "packages-dir": "pypi-staged/manylinux2014/"}
    for upload in (publish, legacy):
        assert set(upload) == {"name", "uses", "with"}
    assert "verify-wheel-runtimes" in jobs["stage-release"]["needs"]
    matrix = jobs["verify-wheel-runtimes"]["strategy"]["matrix"]
    assert matrix["os"] == ["ubuntu-latest", "windows-latest"]
    assert matrix["python-version"] == ["3.10", "3.11", "3.12", "3.13", "3.14", "3.15"]

    ci_jobs = docs["ci.yml"]["jobs"]
    ci_verify = ci_jobs["verify-wheel-runtimes"]
    assert ci_verify["needs"] == ["build-wheels"]
    assert ci_verify["timeout-minutes"] == "15"
    assert ci_verify["strategy"]["fail-fast"] == "false"
    ci_matrix = ci_verify["strategy"]["matrix"]
    assert ci_matrix["os"] == matrix["os"]
    assert ci_matrix["python-version"] == matrix["python-version"]

    ci_uploads = {
        step["with"]["name"]: step
        for step in ci_jobs["build-wheels"]["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@")
    }
    ci_downloads = {
        step["with"]["name"]: step
        for step in ci_verify["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    }
    assert set(ci_downloads) == set(ci_uploads)
    wheel_upload = next(
        step for step in ci_uploads.values() if step["with"].get("path") == "wheelhouse/*.whl"
    )
    proof_upload = next(
        step
        for step in ci_uploads.values()
        if step["with"].get("path") == "windows-repair-proof.json"
    )
    assert wheel_upload["with"].get("if-no-files-found") == "error"
    assert proof_upload.get("if") == "runner.os == 'Windows'"
    assert proof_upload["with"].get("if-no-files-found") == "error"
    assert proof_upload["with"].get("retention-days") == "7"
    assert proof_upload["with"].get("overwrite") == "true"
    wheel_download = ci_downloads[wheel_upload["with"]["name"]]
    assert wheel_download["with"]["path"] == "wheelhouse"
    assert "run-id" not in wheel_download["with"]
    proof_download = ci_downloads[proof_upload["with"]["name"]]
    assert proof_download.get("if") == "runner.os == 'Windows'"
    assert proof_download["with"]["path"] == "windows-proof"
    assert "run-id" not in proof_download["with"]

    for name, job in jobs.items():
        if name not in {"publish-release", "publish-pypi"}:
            assert job.get("permissions", {}).get("id-token") != "write"
        if name != "publish-release":
            assert job.get("permissions", {}).get("contents") != "write"


def _assert_workflow_upload_artifacts(
    workflow_name: str,
    expected_upload_steps: int,
    *,
    max_retention_days: int = 7,
) -> list[str]:
    yaml = pytest.importorskip("yaml")
    workflow_path = Path(__file__).resolve().parents[1] / ".github/workflows" / workflow_name
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))

    upload_steps = []
    expanded_names = []
    for job_name, job in workflow["jobs"].items():
        matrix = job.get("strategy", {}).get("matrix", {})
        matrix_os_values = matrix.get("os")
        legs = (
            [{"os": os_name} for os_name in matrix_os_values]
            if isinstance(matrix_os_values, list) and matrix_os_values
            else [{}]
        )
        for step in job.get("steps", []):
            uses = step.get("uses", "")
            if not uses.startswith("actions/upload-artifact@"):
                continue
            upload_steps.append((job_name, step))
            step_with = step.get("with", {})
            assert step_with.get("overwrite") is True, (
                f"{workflow_name}: {job_name} / {step.get('name')} must set overwrite: true"
            )
            assert step_with.get("if-no-files-found") == "error", (
                f"{workflow_name}: {job_name} / {step.get('name')} must set "
                "if-no-files-found: error"
            )
            retention_days = step_with.get("retention-days")
            assert (
                isinstance(retention_days, int)
                and not isinstance(retention_days, bool)
                and 1 <= retention_days <= max_retention_days
            ), (
                f"{workflow_name}: {job_name} / {step.get('name')} must set integer "
                f"retention-days in 1..{max_retention_days}, got {retention_days!r}"
            )
            artifact_name = step_with.get("name")
            assert isinstance(artifact_name, str) and artifact_name.strip()

            step_if = step.get("if", "")
            for leg in legs:
                os_name = leg.get("os", "")
                if "runner.os == 'Linux'" in step_if and not os_name.startswith("ubuntu"):
                    continue
                if "runner.os == 'Windows'" in step_if and not os_name.startswith("windows"):
                    continue
                resolved_name = artifact_name.replace("${{ matrix.os }}", os_name)
                expanded_names.append(resolved_name)

    assert len(upload_steps) == expected_upload_steps
    assert len(expanded_names) == len(set(expanded_names)), (
        f"Duplicate artifact names in {workflow_name} across jobs/matrix legs: {expanded_names}"
    )
    return expanded_names


def test_release_upload_artifacts_enable_overwrite_and_distinct_names():
    _assert_workflow_upload_artifacts("release.yml", expected_upload_steps=7)


def test_ci_upload_artifacts_enable_overwrite_and_distinct_names():
    yaml = pytest.importorskip("yaml")
    expanded_names = _assert_workflow_upload_artifacts("ci.yml", expected_upload_steps=2)
    assert expanded_names == [
        "wheels-ubuntu-latest",
        "wheels-windows-latest",
        "windows-repair-proof",
    ]

    ci_path = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
    ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    verify_job = ci["jobs"]["verify-wheel-runtimes"]
    assert verify_job["needs"] == ["build-wheels"]
    timeout = verify_job.get("timeout-minutes")
    assert type(timeout) is int and 1 <= timeout <= 30

    verify_os_values = verify_job["strategy"]["matrix"]["os"]
    expanded_downloads = []
    for step in verify_job.get("steps", []):
        if not step.get("uses", "").startswith("actions/download-artifact@"):
            continue
        step_with = step.get("with", {})
        assert "run-id" not in step_with, (
            f"ci.yml: verify-wheel-runtimes / {step.get('name')} must download from the same run"
        )
        artifact_name = step_with.get("name")
        assert isinstance(artifact_name, str) and artifact_name.strip()
        step_if = step.get("if", "")
        for os_name in verify_os_values:
            if "runner.os == 'Linux'" in step_if and not os_name.startswith("ubuntu"):
                continue
            if "runner.os == 'Windows'" in step_if and not os_name.startswith("windows"):
                continue
            expanded_downloads.append(artifact_name.replace("${{ matrix.os }}", os_name))

    assert expanded_downloads == expanded_names


def _makefile_recipe(makefile: str, target: str) -> str:
    match = re.search(rf"^{re.escape(target)}:[^\n]*\n((?:\t[^\n]*\n?)+)", makefile, re.MULTILINE)
    assert match is not None, f"Target {target!r} not found in Makefile"
    return match.group(1)


def test_agents_and_makefile_ci_parity():
    yaml = pytest.importorskip("yaml")
    repo_root = Path(__file__).resolve().parents[1]
    ci_doc = yaml.load(
        (repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    agents_md = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    makefile = (repo_root / "Makefile").read_text(encoding="utf-8")

    pytest_step = next(
        s for s in ci_doc["jobs"]["build-and-test"]["steps"] if s.get("name") == "Run test suite"
    )
    cpp_steps = ci_doc["jobs"]["cpp-tests"]["steps"]
    cpp_linux_build_step = next(
        s
        for s in cpp_steps
        if s.get("name") == "Configure and build C++ libraries and tests with CMake (Linux)"
    )
    cpp_windows_build_step = next(
        s
        for s in cpp_steps
        if s.get("name") == "Configure and build C++ libraries and tests with CMake (Windows)"
    )
    ctest_step = next(
        s for s in cpp_steps if s.get("name") == "Run C++ unit and API tests with CTest"
    )

    pytest_warning_flag = "-W error::pytest.PytestUnknownMarkWarning"
    assert pytest_step["env"]["OPENLBM_REQUIRE_ECCODES"] == "1"
    assert pytest_warning_flag in pytest_step["run"]
    assert "-DBUILD_TESTING=ON" in cpp_linux_build_step["run"]
    assert "-DBUILD_TESTING=ON" in cpp_windows_build_step["run"]
    assert (
        "ctest --test-dir build -C Release --output-on-failure --no-tests=error"
        in ctest_step["run"]
    )

    assert "cpp-tests" in agents_md
    assert "verify-wheel-runtimes" in agents_md
    assert "-DBUILD_TESTING=ON" in agents_md
    assert "-DOPENLBM_WERROR=ON" in agents_md
    assert "cmake -E chdir build ctest -C Release --output-on-failure --no-tests=error" in agents_md
    assert "--test-dir" not in agents_md
    assert "OPENLBM_REQUIRE_ECCODES=1" in agents_md
    assert pytest_warning_flag in agents_md
    assert "tests/test_validation_selftests.py" in agents_md
    assert "tests/test_dry_reference_gate.py" in agents_md

    assert "CTEST" in makefile
    assert "PYTHON" in makefile
    assert re.search(r"^OPENLBM_WERROR\s*\?=\s*OFF$", makefile, re.MULTILINE)
    assert re.search(r"^OPENLBM_TEST_WERROR\s*\?=\s*ON$", makefile, re.MULTILINE)
    assert re.search(r"^OPENLBM_REQUIRE_ECCODES\s*\?=\s*1$", makefile, re.MULTILINE)

    all_recipe = _makefile_recipe(makefile, "all")
    assert "-DOPENLBM_WERROR=$(OPENLBM_WERROR)" in all_recipe
    assert "-DOPENLBM_WERROR=ON" not in all_recipe
    assert "BUILD_TESTING=ON" not in all_recipe

    ctest_recipe = _makefile_recipe(makefile, "ctest")
    assert "-DBUILD_TESTING=ON" in ctest_recipe
    assert "-DOPENLBM_WERROR=$(OPENLBM_TEST_WERROR)" in ctest_recipe
    assert (
        "$(CMAKE) -E chdir $(BUILD_DIR) $(CTEST) -C $(CMAKE_BUILD_TYPE) "
        "--output-on-failure --no-tests=error"
    ) in ctest_recipe
    assert "--test-dir" not in ctest_recipe

    assert "test: ctest" in makefile
    assert (
        "OPENLBM_REQUIRE_ECCODES=$(OPENLBM_REQUIRE_ECCODES) $(PYTHON) -m pytest -v "
        f"{pytest_warning_flag} tests/"
    ) in makefile


def test_linux_ccache_ci_contract():
    yaml = pytest.importorskip("yaml")
    repo_root = Path(__file__).resolve().parents[1]
    ci_doc = yaml.load(
        (repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    action_doc = yaml.load(
        (repo_root / ".github/actions/setup-compiler-cache/action.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    agents_md = (repo_root / "AGENTS.md").read_text(encoding="utf-8")

    build_job = ci_doc["jobs"]["build-and-test"]
    cpp_job = ci_doc["jobs"]["cpp-tests"]

    # Preserve parallel execution between build-and-test and cpp-tests.
    assert "needs" not in build_job
    assert "needs" not in cpp_job

    cfg_step = next(
        s for s in action_doc["runs"]["steps"] if s.get("name") == "Configure ccache (Linux)"
    )
    cfg_run = cfg_step["run"]
    assert 'echo "CMAKE_C_COMPILER_LAUNCHER=ccache"' in cfg_run
    assert 'echo "CMAKE_CXX_COMPILER_LAUNCHER=ccache"' in cfg_run
    assert '"$GITHUB_ENV"' in cfg_run

    for job, install_step_name in (
        (build_job, "Install system dependencies (Ubuntu)"),
        (cpp_job, "Install C++ build dependencies (Ubuntu)"),
    ):
        steps = job["steps"]
        assert any(s.get("uses") == "./.github/actions/setup-compiler-cache" for s in steps)

        install_step = next(s for s in steps if s.get("name") == install_step_name)
        install_run = install_step["run"]
        apt_idx = install_run.index("apt-get install")
        path_snippet = 'echo "/usr/lib/ccache" >> "$GITHUB_PATH"'
        assert path_snippet in install_run
        assert install_run.index(path_snippet) > apt_idx

    build_steps = build_job["steps"]
    wheels_job = ci_doc["jobs"]["build-wheels"]
    linux_cache = next(
        s for s in build_steps if s.get("name") == "Cache ccache compiler objects (Linux)"
    )
    win_cache = next(
        s for s in build_steps if s.get("name") == "Cache sccache compiler objects (Windows)"
    )
    cpp_linux_cache = next(
        s for s in cpp_job["steps"] if s.get("name") == "Cache ccache compiler objects (Linux)"
    )
    cpp_win_cache = next(
        s for s in cpp_job["steps"] if s.get("name") == "Cache sccache compiler objects (Windows)"
    )
    sdist_linux_cache = next(
        s
        for s in wheels_job["steps"]
        if s.get("name") == "Cache sdist ccache compiler objects (Linux)"
    )
    sdist_win_cache = next(
        s
        for s in wheels_job["steps"]
        if s.get("name") == "Cache sdist sccache compiler objects (Windows)"
    )
    expected_hash = "hashFiles('CMakeLists.txt', 'cpp/**', 'tests/*.cpp', 'tests/*.c')"
    expected_sdist_hash = "hashFiles('CMakeLists.txt', 'cpp/**')"
    expected_compiler_caches = [
        (linux_cache, "${{ runner.os }}-build-ccache-v3-", expected_hash),
        (win_cache, "${{ runner.os }}-build-sccache-v2-", expected_hash),
        (cpp_linux_cache, "${{ runner.os }}-cpp-${{ matrix.compiler }}-ccache-v2-", expected_hash),
        (cpp_win_cache, "${{ runner.os }}-cpp-${{ matrix.compiler }}-sccache-", expected_hash),
        (sdist_linux_cache, "${{ runner.os }}-sdist-ccache-", expected_sdist_hash),
        (sdist_win_cache, "${{ runner.os }}-sdist-sccache-", expected_sdist_hash),
    ]
    for step, prefix, hash_expr in expected_compiler_caches:
        assert step["with"]["key"] == f"{prefix}${{{{ {hash_expr} }}}}"
        assert step["with"]["restore-keys"].strip() == prefix

    compiler_cache_steps = [
        step
        for job in ci_doc["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("actions/cache@")
        and step.get("with", {}).get("path") in {"${{ env.CCACHE_DIR }}", "${{ env.SCCACHE_DIR }}"}
    ]
    assert len(compiler_cache_steps) == 6
    prefixes = [step["with"]["restore-keys"].strip() for step in compiler_cache_steps]
    assert len(prefixes) == len(set(prefixes))
    for step in compiler_cache_steps:
        key = step["with"]["key"]
        restore_keys = step["with"]["restore-keys"]
        assert "matrix.python-version" not in key
        assert "matrix.python-version" not in restore_keys
        assert "pyproject.toml" not in key
        assert "pyproject.toml" not in restore_keys

    linux_install = next(
        s
        for s in build_steps
        if s.get("name") == "Install editable package and test extras (Linux)"
    )
    cmake_args = linux_install["env"]["CMAKE_ARGS"]
    assert "-DCMAKE_C_COMPILER_LAUNCHER=ccache" in cmake_args
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" in cmake_args
    assert "ccache --print-stats" in linux_install["run"]
    assert 'test "${cacheable}" -gt 0' in linux_install["run"]

    step_names = [s.get("name") for s in build_steps]
    pytest_idx = step_names.index("Run test suite")
    stats_idx = step_names.index("Report ccache stats (Linux)")
    assert stats_idx > pytest_idx
    stats_step = build_steps[stats_idx]
    assert stats_step["if"] == "runner.os == 'Linux' && always()"
    assert "ccache -s -v || true" in stats_step["run"]

    cpp_linux_compilers = {
        entry["compiler"]
        for entry in cpp_job["strategy"]["matrix"]["include"]
        if entry["os"] == "ubuntu-latest"
    }
    assert cpp_linux_compilers == {"gcc", "clang"}

    cpp_build = next(
        s
        for s in cpp_job["steps"]
        if s.get("name") == "Configure and build C++ libraries and tests with CMake (Linux)"
    )
    assert cpp_build["if"] == "runner.os == 'Linux'"
    assert "-DCMAKE_C_COMPILER_LAUNCHER=ccache" in cpp_build["run"]
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache" in cpp_build["run"]

    assert "CMAKE_C_COMPILER_LAUNCHER=ccache" in agents_md
    assert "CMAKE_CXX_COMPILER_LAUNCHER=ccache" in agents_md
    assert "/usr/lib/ccache" in agents_md


def test_cpp_tests_compiler_matrix_ci_contract():
    yaml = pytest.importorskip("yaml")
    repo_root = Path(__file__).resolve().parents[1]
    ci_doc = yaml.load(
        (repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    cmake_text = (repo_root / "CMakeLists.txt").read_text(encoding="utf-8")

    cpp_job = ci_doc["jobs"]["cpp-tests"]
    assert "${{ matrix.compiler }}" in cpp_job["name"]

    matrix = cpp_job["strategy"]["matrix"]
    assert "os" not in matrix
    assert matrix["include"] == [
        {"os": "ubuntu-latest", "compiler": "gcc"},
        {"os": "ubuntu-latest", "compiler": "clang"},
        {"os": "windows-latest", "compiler": "msvc"},
        {"os": "windows-latest", "compiler": "clang-cl"},
    ]

    steps = cpp_job["steps"]
    expected_hash = "hashFiles('CMakeLists.txt', 'cpp/**', 'tests/*.cpp', 'tests/*.c')"
    win_cache = next(
        s for s in steps if s.get("name") == "Cache sccache compiler objects (Windows)"
    )
    assert (
        win_cache["with"]["key"]
        == f"${{{{ runner.os }}}}-cpp-${{{{ matrix.compiler }}}}-sccache-${{{{ {expected_hash} }}}}"
    )
    assert (
        win_cache["with"]["restore-keys"].strip()
        == "${{ runner.os }}-cpp-${{ matrix.compiler }}-sccache-"
    )

    ubuntu_install = next(
        s for s in steps if s.get("name") == "Install C++ build dependencies (Ubuntu)"
    )
    assert "clang" in ubuntu_install["run"]
    assert "libomp-dev" in ubuntu_install["run"]

    linux_build = next(
        s
        for s in steps
        if s.get("name") == "Configure and build C++ libraries and tests with CMake (Linux)"
    )
    assert "-DOPENLBM_WERROR=ON" in linux_build["run"]
    assert "-DCMAKE_C_COMPILER=clang" in linux_build["run"]
    assert "-DCMAKE_CXX_COMPILER=clang++" in linux_build["run"]

    win_build = next(
        s
        for s in steps
        if s.get("name") == "Configure and build C++ libraries and tests with CMake (Windows)"
    )
    assert win_build["if"] == "runner.os == 'Windows'"
    assert "export CC=clang-cl" in win_build["run"]
    assert "export CXX=clang-cl" in win_build["run"]
    assert "-DCMAKE_C_COMPILER=clang-cl" in win_build["run"]
    assert "-DCMAKE_CXX_COMPILER=clang-cl" in win_build["run"]
    assert "run_with_sccache.sh" in win_build["run"]
    assert "-G Ninja" in win_build["run"]
    assert "-DOPENLBM_WERROR=ON" in win_build["run"]
    assert "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded" in win_build["run"]

    ctest_step = next(s for s in steps if s.get("name") == "Run C++ unit and API tests with CTest")
    assert "if" not in ctest_step
    assert (
        "ctest --test-dir build -C Release --output-on-failure --no-tests=error"
        in ctest_step["run"]
    )

    clang_cl_block = re.search(
        r'if\(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"\)(.*?)elseif\(MSVC\)',
        cmake_text,
        re.DOTALL,
    )
    assert clang_cl_block is not None
    block_text = clang_cl_block.group(1)
    assert (
        'COMPILE_OPTIONS "/clang:-mno-sse3;/clang:-mno-avx;/clang:-mno-avx2;/clang:-mno-fma"'
        in block_text
    )
    assert 'COMPILE_OPTIONS "/arch:AVX2;/clang:-fno-lto"' in block_text


@pytest.mark.skipif(
    sys.platform == "win32" or not all(shutil.which(cmd) for cmd in ("make", "cmake", "ctest")),
    reason="Makefile ctest integration requires POSIX make, cmake, and ctest",
)
def test_makefile_ctest_preexisting_build_testing_off_cache(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    build_dir = tmp_path / "build"
    build_dir_off = tmp_path / "build_off"

    # 1. Pre-configure BUILD_DIR as a library-only build (BUILD_TESTING=OFF).
    preconfigure = subprocess.run(
        [
            "cmake",
            "-S",
            str(repo_root),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=OFF",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert preconfigure.returncode == 0, preconfigure.stdout + preconfigure.stderr
    cache_path = build_dir / "CMakeCache.txt"
    assert "BUILD_TESTING:BOOL=OFF" in cache_path.read_text(encoding="utf-8")

    # Lightweight wrappers forward real `cmake` configure and real `ctest` while
    # building/running only the standalone `cpp_slab_basis_test` target so this
    # regression finishes in a couple of seconds in CI.
    cmake_wrapper = tmp_path / "cmake_wrapper.sh"
    cmake_wrapper.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--build" ]; then\n'
        '  if [ "${SKIP_BUILD:-0}" = "1" ]; then exit 0; fi\n'
        '  exec cmake "$@" --target cpp_slab_basis_test\n'
        "fi\n"
        'exec cmake "$@"\n',
        encoding="utf-8",
    )
    cmake_wrapper.chmod(0o755)

    ctest_wrapper = tmp_path / "ctest_wrapper.sh"
    ctest_wrapper.write_text(
        '#!/bin/sh\nexec ctest "$@" -R ^cpp_slab_basis_test$\n',
        encoding="utf-8",
    )
    ctest_wrapper.chmod(0o755)

    # 2. `make ctest` must flip BUILD_TESTING back to ON, register CTest targets,
    #    and run real CTest with `--no-tests=error`.
    reconfigure_and_test = subprocess.run(
        [
            "make",
            "ctest",
            f"BUILD_DIR={build_dir}",
            f"CMAKE={cmake_wrapper}",
            f"CTEST={ctest_wrapper}",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reconfigure_and_test.returncode == 0, (
        reconfigure_and_test.stdout + reconfigure_and_test.stderr
    )
    cache_after_ctest = cache_path.read_text(encoding="utf-8")
    assert "BUILD_TESTING:BOOL=ON" in cache_after_ctest
    assert re.search(r"^OPENLBM_WERROR:[^=]+=ON$", cache_after_ctest, re.MULTILINE)
    assert "100% tests passed" in reconfigure_and_test.stdout

    listed = subprocess.run(
        ["ctest", "-N"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert listed.returncode == 0, listed.stdout + listed.stderr
    total_match = re.search(r"Total Tests:\s*(\d+)", listed.stdout)
    assert total_match is not None, listed.stdout
    assert int(total_match.group(1)) >= 15, listed.stdout
    for required_test in (
        "cpp_grid_validation_test",
        "cpp_api_compat_test",
        "cpp_solver_compat_test",
        "cpp_imex_schur_test",
        "cpp_c_api_abi_test",
        "c_abi_v01_compat_test",
        "cpp_slab_basis_test",
        "cpp_split_dense_test",
    ):
        assert re.search(rf":\s*{re.escape(required_test)}\b", listed.stdout), listed.stdout

    # 2b. Reusing the same BUILD_DIR for an ordinary `make all` build must reset
    #     OPENLBM_WERROR back to OFF in the shared cache (while remaining overridable).
    ordinary_build = subprocess.run(
        [
            "make",
            "all",
            f"BUILD_DIR={build_dir}",
            f"CMAKE={cmake_wrapper}",
        ],
        cwd=repo_root,
        env={**os.environ, "SKIP_BUILD": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert ordinary_build.returncode == 0, ordinary_build.stdout + ordinary_build.stderr
    cache_after_all = cache_path.read_text(encoding="utf-8")
    assert re.search(r"^OPENLBM_WERROR:[^=]+=OFF$", cache_after_all, re.MULTILINE)

    # 3. Explicitly disabling BUILD_TESTING must fail via `ctest --no-tests=error`
    #    rather than exiting 0 with "No tests were found!!!".
    disabled_test = subprocess.run(
        [
            "make",
            "ctest",
            f"BUILD_DIR={build_dir_off}",
            f"CMAKE={cmake_wrapper}",
            "CMAKE_ARGS=-DBUILD_TESTING=OFF",
        ],
        cwd=repo_root,
        env={**os.environ, "SKIP_BUILD": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    combined = disabled_test.stdout + disabled_test.stderr
    assert disabled_test.returncode != 0, combined
    assert "No tests were found" in combined


def test_composite_actions_yaml_and_ci_compiler_cache():
    yaml = pytest.importorskip("yaml")
    repo_root = Path(__file__).resolve().parents[1]
    action_paths = sorted((repo_root / ".github/actions").glob("*/action.yml"))
    assert action_paths, "Expected at least one composite action under .github/actions/*/action.yml"

    actions = {}
    for path in action_paths:
        source = path.read_text(encoding="utf-8")
        yaml.safe_load(source)
        doc = yaml.load(source, Loader=yaml.BaseLoader)
        assert doc.get("runs", {}).get("using") == "composite"
        steps = doc["runs"].get("steps", [])
        assert steps, f"Composite action {path} must define at least one step"
        for step in steps:
            if "run" in step:
                assert step.get("shell"), f"Composite action {path} run step missing explicit shell"
        actions[path.parent.name] = (doc, source)

    assert "setup-compiler-cache" in actions
    _, action_source = actions["setup-compiler-cache"]
    assert '$sccacheVersion = "0.23.0"' in action_source
    assert "SCCACHE_VERSION=$sccacheVersion" in action_source

    ci_path = repo_root / ".github/workflows/ci.yml"
    ci_source = ci_path.read_text(encoding="utf-8")
    ci_doc = yaml.load(ci_source, Loader=yaml.BaseLoader)
    assert "sccache 0.23.0" not in ci_source

    wrapper_path = repo_root / ".github/scripts/run_with_sccache.sh"
    assert wrapper_path.is_file()

    for job_name in ("build-and-test", "cpp-tests"):
        steps = ci_doc["jobs"][job_name]["steps"]
        assert any(s.get("uses") == "./.github/actions/setup-compiler-cache" for s in steps), (
            f"{job_name} must use ./.github/actions/setup-compiler-cache"
        )
        assert any(".github/scripts/run_with_sccache.sh" in s.get("run", "") for s in steps), (
            f"{job_name} must invoke .github/scripts/run_with_sccache.sh"
        )


@pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"),
    reason="run_with_sccache.sh mock test requires POSIX bash",
)
def test_run_with_sccache_wrapper_behavior(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / ".github/scripts/run_with_sccache.sh"
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    mock_sccache = mock_bin / "sccache"
    mock_sccache.write_text(
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        '  --version) printf "sccache %s\\r\\n" "${MOCK_SCCACHE_VERSION:-0.23.0}" ;;\n'
        "  --start-server) exit 0 ;;\n"
        "  --zero-stats) exit 0 ;;\n"
        "  --show-stats)\n"
        '    printf "Compile requests                 %s\\r\\n" "${MOCK_TOTAL:-2}"\n'
        '    printf "Cache hits                       %s\\r\\n" "${MOCK_HITS:-1}"\n'
        '    printf "Cache misses                     %s\\r\\n" "${MOCK_MISSES:-1}"\n'
        "    ;;\n"
        '  *) echo "unexpected sccache arg: $1" >&2; exit 2 ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    mock_sccache.chmod(0o755)

    base_env = {
        **os.environ,
        "PATH": f"{mock_bin}:{os.environ.get('PATH', '')}",
        "SCCACHE_VERSION": "0.23.0",
    }

    ok = subprocess.run(
        ["bash", str(script), "echo", "build-ran"],
        cwd=repo_root,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "build-ran" in ok.stdout
    assert "sccache cacheable calls: 2" in ok.stdout

    bad_ver = subprocess.run(
        ["bash", str(script), "echo", "should-not-run"],
        cwd=repo_root,
        env={**base_env, "MOCK_SCCACHE_VERSION": "0.22.0"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_ver.returncode != 0
    assert "should-not-run" not in bad_ver.stdout

    zero_calls = subprocess.run(
        ["bash", str(script), "echo", "build-ran"],
        cwd=repo_root,
        env={**base_env, "MOCK_HITS": "0", "MOCK_MISSES": "0"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert zero_calls.returncode != 0
    assert "sccache cacheable calls: 0" in zero_calls.stdout

    cmd_fail = subprocess.run(
        ["bash", str(script), "false"],
        cwd=repo_root,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cmd_fail.returncode != 0

    missing_ver_env = {k: v for k, v in base_env.items() if k != "SCCACHE_VERSION"}
    missing_ver = subprocess.run(
        ["bash", str(script), "echo", "should-not-run"],
        cwd=repo_root,
        env=missing_ver_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_ver.returncode != 0


def test_workflow_and_shell_lint_parity():
    yaml = pytest.importorskip("yaml")
    repo_root = Path(__file__).resolve().parents[1]

    lint_doc = yaml.load(
        (repo_root / ".github/workflows/lint.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert lint_doc["permissions"] == {"contents": "read"}
    lint_steps = lint_doc["jobs"]["lint"]["steps"]

    py_cpp_pip_step = next(
        s for s in lint_steps if s.get("name") == "Install Ruff, clang-format, and mypy"
    )
    for pinned_pkg in ("ruff==0.17.6", "clang-format==18.1.8", "mypy==2.4.1"):
        assert pinned_pkg in py_cpp_pip_step["run"]

    actionlint_step = next(
        s for s in lint_steps if s.get("name") == "Install actionlint and ShellCheck"
    )
    assert (
        "python -m pip install --no-cache-dir --only-binary=:all: shellcheck-py==0.12.0.1"
        in actionlint_step["run"]
    )
    assert actionlint_step["env"]["ACTIONLINT_VERSION"] == "1.7.12"
    assert re.fullmatch(r"[0-9a-f]{64}", actionlint_step["env"]["ACTIONLINT_SHA256"])
    assert "sha256sum -c -" in actionlint_step["run"]
    assert 'echo "${install_dir}" >> "$GITHUB_PATH"' in actionlint_step["run"]

    assert any(s.get("run") == "make lint-ci" for s in lint_steps)

    makefile = (repo_root / "Makefile").read_text(encoding="utf-8")
    lint_ci_recipe = _makefile_recipe(makefile, "lint-ci")
    assert "git ls-files -z" in lint_ci_recipe
    assert "$(ACTIONLINT)" in lint_ci_recipe
    assert "$(SHELLCHECK)" in lint_ci_recipe

    pre_commit_doc = yaml.safe_load(
        (repo_root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    repos = {entry["repo"]: entry for entry in pre_commit_doc["repos"]}
    for repo_url, hook_id in (
        ("https://github.com/rhysd/actionlint", "actionlint"),
        ("https://github.com/shellcheck-py/shellcheck-py", "shellcheck"),
    ):
        assert repo_url in repos
        assert re.fullmatch(r"[0-9a-f]{40}", repos[repo_url]["rev"])
        assert any(h["id"] == hook_id for h in repos[repo_url]["hooks"])

    rpm_script = (repo_root / ".github/scripts/verify_libgomp_source_rpm.sh").read_text(
        encoding="utf-8"
    )
    assert "export GNUPGHOME=$(" not in rpm_script
    assert "GNUPGHOME=$(mktemp -d)\nexport GNUPGHOME\n" in rpm_script

    agents_md = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    assert "make lint-ci" in agents_md
    assert "actionlint" in agents_md
    assert "shellcheck" in agents_md


def test_release_workflow_lint_and_cpp_tests_gates():
    yaml = pytest.importorskip("yaml")
    repo_root = Path(__file__).resolve().parents[1]

    lint_doc = yaml.load(
        (repo_root / ".github/workflows/lint.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    release_doc = yaml.load(
        (repo_root / ".github/workflows/release.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    agents_md = (repo_root / "AGENTS.md").read_text(encoding="utf-8")

    assert release_doc["permissions"] == {"contents": "read"}
    jobs = release_doc["jobs"]

    # Both gate jobs run in parallel with verify-and-build and inherit read-only permissions.
    for gate_name in ("lint", "cpp-tests"):
        assert gate_name in jobs
        gate_job = jobs[gate_name]
        assert "needs" not in gate_job
        assert "permissions" not in gate_job

    # Verify release lint job matches lint.yml pinned versions and check commands.
    lint_ci_steps = lint_doc["jobs"]["lint"]["steps"]
    lint_ci_pip = next(
        s for s in lint_ci_steps if s.get("name") == "Install Ruff, clang-format, and mypy"
    )
    lint_ci_actionlint = next(
        s for s in lint_ci_steps if s.get("name") == "Install actionlint and ShellCheck"
    )

    rel_lint = jobs["lint"]
    assert rel_lint["runs-on"] == "ubuntu-24.04"
    rel_lint_steps = rel_lint["steps"]
    rel_lint_checkout = next(
        s for s in rel_lint_steps if s.get("uses", "").startswith("actions/checkout@")
    )
    assert rel_lint_checkout["with"]["persist-credentials"] == "false"

    rel_lint_pip = next(
        s for s in rel_lint_steps if s.get("name") == "Install Ruff, clang-format, and mypy"
    )
    assert rel_lint_pip["run"] == lint_ci_pip["run"]
    for pinned_pkg in ("ruff==0.17.6", "clang-format==18.1.8", "mypy==2.4.1"):
        assert pinned_pkg in rel_lint_pip["run"]

    rel_lint_actionlint = next(
        s for s in rel_lint_steps if s.get("name") == "Install actionlint and ShellCheck"
    )
    assert rel_lint_actionlint["env"] == lint_ci_actionlint["env"]
    assert rel_lint_actionlint["run"] == lint_ci_actionlint["run"]

    rel_lint_runs = [s.get("run", "") for s in rel_lint_steps]
    for expected_cmd in ("make lint", "make lint-ci", "make typecheck", "make format-check"):
        assert expected_cmd in rel_lint_runs

    # Verify release cpp-tests job covers Linux and Windows with WERROR and CTest --no-tests=error.
    rel_cpp = jobs["cpp-tests"]
    assert rel_cpp["runs-on"] == "${{ matrix.os }}"
    assert rel_cpp["strategy"]["fail-fast"] == "false"
    assert rel_cpp["strategy"]["matrix"]["os"] == ["ubuntu-latest", "windows-latest"]

    rel_cpp_steps = rel_cpp["steps"]
    rel_cpp_checkout = next(
        s for s in rel_cpp_steps if s.get("uses", "").startswith("actions/checkout@")
    )
    assert rel_cpp_checkout["with"]["persist-credentials"] == "false"

    rel_cpp_build = next(
        s
        for s in rel_cpp_steps
        if s.get("name") == "Configure and build C++ libraries and tests with CMake"
    )
    assert "-DCMAKE_BUILD_TYPE=Release" in rel_cpp_build["run"]
    assert "-DBUILD_TESTING=ON" in rel_cpp_build["run"]
    assert "-DOPENLBM_WERROR=ON" in rel_cpp_build["run"]
    assert "cmake --build build --config Release --parallel" in rel_cpp_build["run"]

    rel_cpp_ctest = next(
        s for s in rel_cpp_steps if s.get("name") == "Run C++ unit and API tests with CTest"
    )
    assert (
        "ctest --test-dir build -C Release --output-on-failure --no-tests=error"
        in rel_cpp_ctest["run"]
    )

    # Verify stage-release requires both new gates alongside existing build/verification jobs.
    assert set(jobs["stage-release"]["needs"]) == {
        "lint",
        "cpp-tests",
        "verify-and-build",
        "verify-source-windows",
        "build-wheels",
        "manylinux2014",
        "verify-wheel-runtimes",
    }

    # Verify verify-and-build still builds source archives with plain `make` (default WERROR=OFF).
    source_verify_step = next(
        s
        for s in jobs["verify-and-build"]["steps"]
        if s.get("name") == "Build and test both source archives from clean extraction"
    )
    assert "\n    make\n" in source_verify_step["run"]
    assert "OPENLBM_WERROR=ON" not in source_verify_step["run"]

    # Verify AGENTS.md documents release workflow parity with lint and cpp-tests.
    assert ".github/workflows/release.yml" in agents_md
    assert "stage-release" in agents_md


MAX_WORKFLOW_JOB_TIMEOUT_MINUTES = 30


def _validate_workflow_job_timeouts(
    doc: object,
    workflow_name: str,
    *,
    max_timeout_minutes: int = MAX_WORKFLOW_JOB_TIMEOUT_MINUTES,
) -> None:
    assert isinstance(doc, dict), f"{workflow_name} must parse to a YAML mapping"
    jobs = doc.get("jobs")
    assert isinstance(jobs, dict) and jobs, f"{workflow_name} must define at least one job"
    for job_name, job in jobs.items():
        assert isinstance(job, dict), f"{workflow_name} job {job_name!r} must be a mapping"
        assert "timeout-minutes" in job, (
            f"{workflow_name} job {job_name!r} must declare timeout-minutes"
        )
        timeout = job["timeout-minutes"]
        assert type(timeout) is int, (
            f"{workflow_name} job {job_name!r} timeout-minutes must be an int, got {timeout!r}"
        )
        assert 1 <= timeout <= max_timeout_minutes, (
            f"{workflow_name} job {job_name!r} timeout-minutes must be between 1 and "
            f"{max_timeout_minutes}, got {timeout!r}"
        )


def test_all_workflow_jobs_declare_bounded_timeouts():
    yaml = pytest.importorskip("yaml")
    workflows = Path(__file__).resolve().parents[1] / ".github/workflows"
    workflow_paths = sorted(workflows.glob("*.yml"))
    assert {"ci.yml", "lint.yml", "release.yml"} <= {p.name for p in workflow_paths}

    for path in workflow_paths:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        _validate_workflow_job_timeouts(doc, path.name)


@pytest.mark.parametrize(
    "job_config",
    [
        {"runs-on": "ubuntu-latest"},
        {"runs-on": "ubuntu-latest", "timeout-minutes": None},
        {"runs-on": "ubuntu-latest", "timeout-minutes": True},
        {"runs-on": "ubuntu-latest", "timeout-minutes": False},
        {"runs-on": "ubuntu-latest", "timeout-minutes": "10"},
        {"runs-on": "ubuntu-latest", "timeout-minutes": 10.0},
        {"runs-on": "ubuntu-latest", "timeout-minutes": 10.5},
        {"runs-on": "ubuntu-latest", "timeout-minutes": 0},
        {"runs-on": "ubuntu-latest", "timeout-minutes": -5},
        {"runs-on": "ubuntu-latest", "timeout-minutes": MAX_WORKFLOW_JOB_TIMEOUT_MINUTES + 1},
        {"runs-on": "ubuntu-latest", "timeout-minutes": 360},
    ],
)
def test_workflow_timeout_validator_rejects_invalid_jobs(job_config):
    with pytest.raises(AssertionError):
        _validate_workflow_job_timeouts({"jobs": {"sample": job_config}}, "sample.yml")


def test_workflow_timeout_validator_accepts_boundary_values():
    _validate_workflow_job_timeouts(
        {
            "jobs": {
                "min-job": {"runs-on": "ubuntu-latest", "timeout-minutes": 1},
                "max-job": {
                    "runs-on": "ubuntu-latest",
                    "timeout-minutes": MAX_WORKFLOW_JOB_TIMEOUT_MINUTES,
                },
            }
        },
        "sample.yml",
    )
