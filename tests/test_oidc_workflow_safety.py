"""Exercise the release workflow's staging/identity gates without any publication or network."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest


def _inline(step):
    return step["run"].split("python3 - <<'PY'\n", 1)[1].split("\nPY", 1)[0] + "\n"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(code, cwd, env, *, accepted=True):
    # Mock only GitHub reads, not the real local archive/metadata/hash/tag checks.
    # This prelude never invokes gh or a real API; other subprocess calls (git) are local.
    prelude = """
import hashlib, json, os, subprocess
# Test under the advertised Python 3.10 standard-library surface even on newer CI.
if hasattr(hashlib, 'file_digest'):
    delattr(hashlib, 'file_digest')
_original_check_output = subprocess.check_output

def _fixture_check_output(args, *a, **kw):
    if args[:2] == ['gh', 'api']:
        with open(os.environ['FAKE_GH'], encoding='utf-8') as f:
            return json.dumps(json.load(f)[args[2]]).encode()
    assert args[0] == 'git', args
    return _original_check_output(args, *a, **kw)

subprocess.check_output = _fixture_check_output
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", prelude + code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (result.returncode == 0) == accepted, result.stdout + result.stderr


@pytest.fixture
def workflow():
    yaml = pytest.importorskip("yaml")
    path = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    stage = next(s for s in jobs["stage-release"]["steps"] if s.get("id") == "stage-pypi")
    verify = next(
        s
        for s in jobs["publish-pypi"]["steps"]
        if s["name"] == "Verify approved run identity, distributions, and GitHub Release"
    )
    gnu = next(
        s
        for s in jobs["stage-release"]["steps"]
        if s["name"] == "Verify and stage corresponding GNU source separately"
    )
    release = next(
        s for s in jobs["publish-release"]["steps"] if s["name"] == "Publish GitHub Release"
    )
    for step in (stage, verify, gnu, release):
        compile(_inline(step), "<workflow-inline-fixture>", "exec")
    return tuple(_inline(step) for step in (stage, verify, gnu, release))


def test_stage_and_protected_publish_identity(workflow, tmp_path):
    stage, verify, _, release = workflow
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "fixture",
        ],
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True
    ).strip()
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in {"GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH"}
    }
    env.update(
        {
            "VERSION": "0.2.0",
            "RELEASE_TAG": "v0.2.0",
            "CONTEXT_SHA": commit,
            "SOURCE_COMMIT": commit,
            "GITHUB_REPOSITORY": "zsy1207/OpenLBM",
            "REPOSITORY": "zsy1207/OpenLBM",
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_REF": "refs/tags/v0.2.0",
            "GITHUB_REF_TYPE": "tag",
            "GITHUB_RUN_ID": "100",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_OUTPUT": str(tmp_path / "outputs"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "FAKE_GH": str(tmp_path / "fake-gh.json"),
        }
    )
    assets = tmp_path / "release-assets"
    assets.mkdir()
    sd = assets / "openlbm-0.2.0.tar.gz"
    source = assets / "openlbm-0.2.0-src.tar.gz"
    source.write_bytes(b"git source archive fixture")
    wheels = [
        assets / f"openlbm-0.2.0-py3-none-{tag}.whl"
        for tag in (
            "manylinux_2_28_x86_64",
            "manylinux_2_17_x86_64.manylinux2014_x86_64",
            "win_amd64",
        )
    ]
    metadata = b"Metadata-Version: 2.1\nName: openlbm\nVersion: 0.2.0\nRequires-Python: >=3.10\n\n"
    restricted = metadata.replace(b">=3.10", b"<3.14,>=3.10")
    root = tmp_path / "pypi-staged"
    legacy = next(w for w in wheels if "manylinux2014" in w.name)

    def write_distributions(ranges):
        with tarfile.open(sd, "w:gz") as z:
            entry = tarfile.TarInfo("openlbm-0.2.0/PKG-INFO")
            entry.size = len(ranges[sd])
            z.addfile(entry, io.BytesIO(ranges[sd]))
        for wheel in wheels:
            with zipfile.ZipFile(wheel, "w") as z:
                z.writestr("openlbm-0.2.0.dist-info/METADATA", ranges[wheel])
        (assets / "SHA256SUMS.txt").write_text(
            "".join(f"{_sha(p)}  {p.name}\n" for p in (sd, source, *wheels)), encoding="utf-8"
        )

    correct_metadata = {p: restricted if p == legacy else metadata for p in (sd, *wheels)}
    # Reject a validly hashed distribution with the wrong Python support range.
    for package in correct_metadata:
        wrong = metadata if package == legacy else restricted
        write_distributions({**correct_metadata, package: wrong})
        _run(stage, tmp_path, env, accepted=False)
        shutil.rmtree(root)
    write_distributions(correct_metadata)
    _run(stage, tmp_path, env)
    expected = {sd.name, *(p.name for p in wheels)}
    assert {p.name for p in (root / "dist").iterdir()} == expected
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_commit"] == commit and set(manifest["files"]) == expected
    env["MANIFEST_SHA256"] = _sha(root / "manifest.json")
    api = {
        "repos/zsy1207/OpenLBM/git/ref/tags/v0.2.0": {"object": {"type": "tag", "sha": "a" * 40}},
        "repos/zsy1207/OpenLBM/git/tags/" + "a" * 40: {"object": {"type": "commit", "sha": commit}},
        "repos/zsy1207/OpenLBM/releases/tags/v0.2.0": {
            "tag_name": "v0.2.0",
            "draft": False,
            "published_at": "fixture",
            "assets": [
                {
                    "name": n,
                    "state": "uploaded",
                    "digest": "sha256:" + m["sha256"],
                    "size": m["size"],
                }
                for n, m in manifest["files"].items()
            ]
            + [
                {
                    "name": "gcc-8.5.0-26.el8_10.alma.1.src.rpm",
                    "state": "uploaded",
                    "digest": "sha256:0911864c260a75ae030f3144616e7e5e1359e04ce1c9730ab83906486e3bc79f",
                },
                {"name": "GNU-RUNTIME-SHA256SUMS.txt", "state": "uploaded"},
            ],
        },
    }
    mock = Path(env["FAKE_GH"])
    mock.write_text(json.dumps(api), encoding="utf-8")

    def verify_uploads(run_env):
        _run(verify, tmp_path, run_env)
        first = root / "dist"
        second = root / "manylinux2014"
        assert {p.name for p in first.iterdir()} == expected - {legacy.name}
        assert list(second.iterdir()) == [second / legacy.name]
        for folder in (first, second):
            for path in folder.iterdir():
                assert _sha(path) == manifest["files"][path.name]["sha256"]
        # A rerun downloads a fresh copy of the unchanged staging artifact.
        (second / legacy.name).rename(first / legacy.name)
        second.rmdir()

    verify_uploads(env)
    for attempt in ("2", "3"):
        verify_uploads({**env, "GITHUB_RUN_ATTEMPT": attempt})
    _run(release, tmp_path, env)
    for key, wrong in (
        ("GITHUB_EVENT_NAME", "workflow_dispatch"),
        ("GITHUB_REF_TYPE", "branch"),
        ("GITHUB_RUN_ID", "101"),
        ("GITHUB_RUN_ATTEMPT", "0"),
        ("GITHUB_RUN_ATTEMPT", "abc"),
        ("GITHUB_RUN_ATTEMPT", ""),
        ("GITHUB_RUN_ATTEMPT", "-1"),
        ("MANIFEST_SHA256", "0" * 64),
    ):
        _run(verify, tmp_path, {**env, key: wrong}, accepted=False)
    extra = root / "dist" / source.name
    extra.write_bytes(b"must not publish Git source")
    _run(verify, tmp_path, env, accepted=False)
    extra.unlink()
    target = root / "dist" / sd.name
    correct = target.read_bytes()
    target.write_bytes(correct + b"tampered")
    _run(verify, tmp_path, env, accepted=False)
    target.write_bytes(correct)
    moved = copy.deepcopy(api)
    moved["repos/zsy1207/OpenLBM/git/tags/" + "a" * 40]["object"]["sha"] = "b" * 40
    mock.write_text(json.dumps(moved), encoding="utf-8")
    _run(verify, tmp_path, env, accepted=False)
    _run(release, tmp_path, env, accepted=False)
    changed = copy.deepcopy(api)
    changed["repos/zsy1207/OpenLBM/releases/tags/v0.2.0"]["assets"][0]["digest"] = (
        "sha256:" + "b" * 64
    )
    mock.write_text(json.dumps(changed), encoding="utf-8")
    _run(verify, tmp_path, env, accepted=False)
    # Reject a rerun attempt lower than the staged manifest's run_attempt.
    mock.write_text(json.dumps(api), encoding="utf-8")
    shutil.rmtree(root)
    env_attempt2 = {**env, "GITHUB_RUN_ATTEMPT": "2"}
    _run(stage, tmp_path, env_attempt2)
    env_attempt2["MANIFEST_SHA256"] = _sha(root / "manifest.json")
    verify_uploads(env_attempt2)
    verify_uploads({**env_attempt2, "GITHUB_RUN_ATTEMPT": "3"})
    _run(verify, tmp_path, {**env_attempt2, "GITHUB_RUN_ATTEMPT": "1"}, accepted=False)


def test_exact_gnu_source_gate_rejects_unverified_source(workflow, tmp_path):
    _, _, gnu, _ = workflow
    source = tmp_path / "gnu-runtime-source"
    source.mkdir()
    (tmp_path / "release-assets").mkdir()
    rpm = "gcc-8.5.0-26.el8_10.alma.1.src.rpm"
    (source / rpm).write_bytes(b"not an official RPM")
    (source / "SHA256SUMS.txt").write_text(f"{_sha(source / rpm)}  {rpm}\n", encoding="utf-8")
    for name in ("rpm-signature.log", "source-rpm-metadata.txt", "source-provenance.txt"):
        (source / name).write_text("fixture\n", encoding="utf-8")
    _run(gnu, tmp_path, dict(os.environ), accepted=False)
