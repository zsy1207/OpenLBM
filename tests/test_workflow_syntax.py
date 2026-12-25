"""Regression for valid workflow scalar quoting and tag-only production writes."""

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
    proof_install = "python -m pip install --no-deps --only-binary=:all: pefile==2024.8.26"
    for doc in (docs["ci.yml"], docs["release.yml"]):
        steps = [step for job in doc["jobs"].values() for step in job.get("steps", [])]
        validators = [
            step for step in steps if step.get("name") == "Install Windows PE proof validator"
        ]
        assert validators and all(step.get("run") == proof_install for step in validators)
    release = docs["release.yml"]
    assert "workflow_dispatch" in release["on"] and release["on"]["push"]["tags"] == ["v*.*.*"]
    jobs = release["jobs"]
    expected_gate = (
        "github.repository == 'zsy1207/OpenLBM' && "
        "github.event_name == 'push' && "
        "github.ref_type == 'tag' && "
        "github.ref == format('refs/tags/{0}', needs.verify-and-build.outputs.tag)"
    )
    for publisher in ("publish-release", "publish-pypi"):
        assert jobs[publisher]["if"] == expected_gate
    pypi = jobs["publish-pypi"]
    assert pypi["needs"] == ["verify-and-build", "stage-release", "publish-release"]
    assert pypi["environment"]["name"] == "pypi"
    assert pypi["permissions"] == {"contents": "read", "id-token": "write"}
    assert len(pypi["steps"]) == 3
    download, verify, publish = pypi["steps"]
    assert download["uses"].startswith("actions/download-artifact@")
    subset_upload = next(
        s
        for s in jobs["stage-release"]["steps"]
        if s.get("name") == "Upload exact PyPI subset (no publication)"
    )
    assert download["with"]["name"] == subset_upload["with"]["name"]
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
    assert "env" not in publish
    assert "verify-wheel-runtimes" in jobs["stage-release"]["needs"]
    matrix = jobs["verify-wheel-runtimes"]["strategy"]["matrix"]
    assert matrix["os"] == ["ubuntu-latest", "windows-latest"]
    assert matrix["python-version"] == ["3.10", "3.11", "3.12", "3.13", "3.14", "3.15"]
    for name, job in jobs.items():
        if name not in {"publish-release", "publish-pypi"}:
            assert job.get("permissions", {}).get("id-token") != "write"
        if name != "publish-release":
            assert job.get("permissions", {}).get("contents") != "write"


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
    ctest_step = next(
        s
        for s in ci_doc["jobs"]["cpp-tests"]["steps"]
        if s.get("name") == "Run C++ unit and API tests with CTest"
    )

    pytest_warning_flag = "-W error::pytest.PytestUnknownMarkWarning"
    assert pytest_step["env"]["OPENLBM_REQUIRE_ECCODES"] == "1"
    assert pytest_warning_flag in pytest_step["run"]
    assert "ctest --test-dir build -C Release --output-on-failure" in ctest_step["run"]

    assert "cpp-tests" in agents_md
    assert "ctest --test-dir build -C Release --output-on-failure" in agents_md
    assert "OPENLBM_REQUIRE_ECCODES=1" in agents_md
    assert pytest_warning_flag in agents_md

    assert "CTEST" in makefile
    assert "PYTHON" in makefile
    assert "OPENLBM_REQUIRE_ECCODES ?= 1" in makefile
    assert "ctest: all" in makefile
    assert "$(CTEST) --test-dir $(BUILD_DIR) -C $(CMAKE_BUILD_TYPE) --output-on-failure" in makefile
    assert "test: ctest" in makefile
    assert (
        "OPENLBM_REQUIRE_ECCODES=$(OPENLBM_REQUIRE_ECCODES) $(PYTHON) -m pytest -v "
        f"{pytest_warning_flag} tests/"
    ) in makefile
