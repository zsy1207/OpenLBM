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
    assert (
        jobs["publish-release"]["if"]
        == "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
    )
    assert "verify-wheel-runtimes" in jobs["stage-release"]["needs"]
    matrix = jobs["verify-wheel-runtimes"]["strategy"]["matrix"]
    assert matrix["os"] == ["ubuntu-latest", "windows-latest"]
    assert matrix["python-version"] == ["3.10", "3.11", "3.12", "3.13", "3.14", "3.15"]
    for name, job in jobs.items():
        if name != "publish-release":
            assert job.get("permissions", {}).get("id-token") != "write"
            assert job.get("permissions", {}).get("contents") != "write"
