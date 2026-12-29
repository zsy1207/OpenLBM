"""Offline fixtures for protected GitHub Release approval, not publication."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
from test_oidc_workflow_safety import _inline, _run

REPO = "zsy1207/OpenLBM"
GET_ENV = f"repos/{REPO}/environments/github-release"
GET_APPROVALS = f"repos/{REPO}/actions/runs/42/approvals"
VERSION = "0.3.0"
TAG = "v" + VERSION
GET_TAG = f"repos/{REPO}/git/ref/tags/{TAG}"
FILES = (
    f"openlbm-{VERSION}.tar.gz",
    f"openlbm-{VERSION}-src.tar.gz",
    f"openlbm-{VERSION}-py3-none-manylinux_2_28_x86_64.whl",
    f"openlbm-{VERSION}-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    f"openlbm-{VERSION}-py3-none-win_amd64.whl",
    "SHA256SUMS.txt",
    "gcc-8.5.0-26.el8_10.alma.1.src.rpm",
    "GNU-RUNTIME-SHA256SUMS.txt",
    "GNU-RUNTIME-rpm-signature.log",
    "GNU-RUNTIME-source-metadata.txt",
    "GNU-RUNTIME-source-provenance.txt",
)


def get_output(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines())


def person(uid, login):
    return {"id": uid, "login": login, "type": "User"}


@pytest.fixture
def staged(tmp_path):
    yaml = pytest.importorskip("yaml")
    path = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"
    jobs = yaml.safe_load(path.read_text())["jobs"]
    stage = jobs["stage-release"]["steps"]
    preflight = _inline(next(s for s in stage if s.get("id") == "release-protection"))
    seal = _inline(next(s for s in stage if s.get("id") == "seal-release"))
    verify = _inline(
        next(
            s
            for s in jobs["publish-release"]["steps"]
            if "independent deployment approval" in s["name"]
        )
    )
    root = tmp_path / "release-assets"
    root.mkdir()
    for name in FILES:
        (root / name).write_bytes(("fixture only " + name).encode())
    pypi = tmp_path / "pypi-staged"
    pypi.mkdir()
    dist = pypi / "dist"
    dist.mkdir()
    files = {}
    for name in FILES:
        if name == f"openlbm-{VERSION}.tar.gz" or name.endswith(".whl"):
            data = (root / name).read_bytes()
            (dist / name).write_bytes(data)
            files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    manifest = {
        "repository": REPO,
        "run_id": "42",
        "run_attempt": "1",
        "source_commit": "a" * 40,
        "version": VERSION,
        "tag": TAG,
        "files": files,
    }
    (pypi / "manifest.json").write_text(json.dumps(manifest))
    config = {
        "id": 11,
        "name": "github-release",
        "protection_rules": [
            {
                "type": "required_reviewers",
                "prevent_self_review": True,
                "reviewers": [
                    {"type": "User", "reviewer": person(1, "tagger")},
                    {"type": "User", "reviewer": person(2, "other-reviewer")},
                ],
            }
        ],
    }
    approvals = []
    gh_path = tmp_path / "gh.json"

    def fake_gh(conf, rows, tag_commit="a" * 40):
        gh_path.write_text(
            json.dumps(
                {
                    GET_ENV: conf,
                    GET_APPROVALS: rows,
                    GET_TAG: {"object": {"type": "commit", "sha": tag_commit}},
                }
            )
        )

    fake_gh(config, approvals)
    outputs = tmp_path / "outputs"
    summary = tmp_path / "summary"
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in {"GITHUB_TOKEN", "GH_TOKEN", "PYTHONPATH", "PYTHONOPTIMIZE"}
    }
    env.update(
        {
            "FAKE_GH": str(gh_path),
            "GITHUB_OUTPUT": str(outputs),
            "GITHUB_STEP_SUMMARY": str(summary),
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_REF_TYPE": "tag",
            "GITHUB_REF": f"refs/tags/{TAG}",
            "GITHUB_RUN_ID": "42",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_ACTOR_ID": "1",
            "GITHUB_TRIGGERING_ACTOR": "tagger",
            "SOURCE_COMMIT": "a" * 40,
            "CONTEXT_SHA": "b" * 40,
            "VERSION": VERSION,
            "RELEASE_TAG": TAG,
            "PYPI_MANIFEST_SHA256": hashlib.sha256(
                (pypi / "manifest.json").read_bytes()
            ).hexdigest(),
        }
    )
    _run(preflight, tmp_path, env)
    protected = get_output(outputs)
    env.update(
        {
            "RELEASE_ENV_ID": protected["environment_id"],
            "RELEASE_PROTECTION_SHA": protected["protection_sha256"],
        }
    )
    _run(seal, tmp_path, env)
    digest = get_output(outputs)["sha256"]
    env["APPROVAL_SHA256"] = digest
    approved = {
        "state": "approved",
        "comment": f"openlbm-release-sha256={digest}",
        "environments": [{"id": config["id"], "name": config["name"]}],
        "user": person(2, "other-reviewer"),
    }
    fake_gh(config, [approved])
    assert approved["comment"] in summary.read_text()
    return preflight, seal, verify, env, root, config, approved, fake_gh


def test_stage_seal_and_exact_deployment_approval(tmp_path, staged):
    _, _, verify, env, *_ = staged
    _run(verify, tmp_path, env)


def test_exact_staged_wheel_inputs(tmp_path, staged, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / ".github/scripts"))
    from verify_staged_wheel import verify_staging

    _, _, _, env, assets, *_ = staged
    pypi = tmp_path / "pypi-staged"
    args = (assets, pypi, env["APPROVAL_SHA256"], env["PYPI_MANIFEST_SHA256"])
    verify_staging(*args)
    wheel = next((pypi / "dist").glob("*manylinux2014*.whl"))
    for candidate in (
        assets / "RELEASE-APPROVAL.json",
        assets / wheel.name,
        pypi / "manifest.json",
        wheel,
    ):
        original = candidate.read_bytes()
        candidate.write_bytes(b"!" + original[1:])
        with pytest.raises(RuntimeError):
            verify_staging(*args)
        candidate.write_bytes(original)
    (pypi / "dist" / "extra.whl").write_bytes(b"unlisted")
    with pytest.raises(RuntimeError, match="PyPI inventory"):
        verify_staging(*args)


@pytest.mark.parametrize(
    "failure",
    [
        "missing-environment",
        "empty-protection",
        "unknown-self-policy",
        "self-only",
        "team-only",
    ],
)
def test_release_environment_fail_closed(tmp_path, staged, failure):
    preflight, _, verify, env, _, config, approved, fake_gh = staged
    config = copy.deepcopy(config)
    rule = config["protection_rules"][0]
    if failure == "missing-environment":
        Path(env["FAKE_GH"]).write_text("{}")
    else:
        if failure == "empty-protection":
            config["protection_rules"] = []
        elif failure == "unknown-self-policy":
            del rule["prevent_self_review"]
        elif failure == "self-only":
            rule["reviewers"] = rule["reviewers"][:1]
        elif failure == "team-only":
            rule["reviewers"] = [{"type": "Team", "reviewer": {"id": 5}}]
        fake_gh(config, [approved])
    _run(preflight, tmp_path, env, accepted=False)
    _run(verify, tmp_path, env, accepted=False)


@pytest.mark.parametrize(
    "failure",
    [
        "no-approval",
        "wrong-comment",
        "self-actor",
        "self-rerunner",
        "unlisted-user",
        "wrong-environment",
        "rejected",
        "changed-environment-id",
        "changed-reviewers",
        "changed-self-policy",
        "moved-tag",
    ],
)
def test_exact_independent_review_fail_closed(tmp_path, staged, failure):
    _, _, verify, env, _, config, approved, fake_gh = staged
    config, row = copy.deepcopy(config), copy.deepcopy(approved)
    rows = [row]
    if failure == "no-approval":
        rows = []
    elif failure == "wrong-comment":
        row["comment"] = "looks good"
    elif failure == "self-actor":
        row["user"] = person(1, "tagger")
    elif failure == "self-rerunner":
        env = {**env, "GITHUB_TRIGGERING_ACTOR": "OTHER-REVIEWER"}
    elif failure == "unlisted-user":
        row["user"] = person(999, "not-a-reviewer")
    elif failure == "wrong-environment":
        row["environments"][0]["name"] = "pypi"
    elif failure == "rejected":
        rows = [row, {**row, "state": "rejected"}]
    elif failure == "changed-environment-id":
        config["id"] = row["environments"][0]["id"] = 22
    elif failure == "changed-reviewers":
        config["protection_rules"][0]["reviewers"].append(
            {"type": "User", "reviewer": person(3, "new-reviewer")}
        )
    elif failure == "changed-self-policy":
        config["protection_rules"][0]["prevent_self_review"] = False
    fake_gh(config, rows, tag_commit="e" * 40 if failure == "moved-tag" else "a" * 40)
    _run(verify, tmp_path, env, accepted=False)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("GITHUB_RUN_ID", "43"),
        ("GITHUB_RUN_ATTEMPT", "2"),
        ("CONTEXT_SHA", "c" * 40),
        ("SOURCE_COMMIT", "c" * 40),
        ("PYPI_MANIFEST_SHA256", "f" * 64),
        ("APPROVAL_SHA256", "f" * 64),
        ("GITHUB_EVENT_NAME", "workflow_dispatch"),
        ("GITHUB_REF_TYPE", "branch"),
        ("GITHUB_REF", "refs/tags/v0.3.1"),
        ("GITHUB_REPOSITORY", "elsewhere/OpenLBM"),
    ],
)
def test_wrong_run_receipt_fail_closed(tmp_path, staged, key, value):
    _, _, verify, env, *_ = staged
    _run(verify, tmp_path, {**env, key: value}, accepted=False)


@pytest.mark.parametrize("failure", ["wheel", "gnu", "seal", "extra", "missing", "rewritten"])
def test_asset_substitution_fail_closed(tmp_path, staged, failure):
    _, _, verify, env, root, *_ = staged
    if failure == "extra":
        (root / "extra.whl").write_bytes(b"not approved")
    elif failure == "missing":
        (root / FILES[1]).unlink()
    elif failure == "rewritten":
        # Even internally self-consistent rewritten seal must not match
        # the separately retained stage output SHA or human approval.
        target = root / FILES[2]
        target.write_bytes(b"different")
        path = root / "RELEASE-APPROVAL.json"
        data = json.loads(path.read_bytes())
        data["files"][target.name] = {
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "size": target.stat().st_size,
        }
        path.write_text(json.dumps(data))
    else:
        name = {
            "wheel": FILES[2],
            "gnu": "GNU-RUNTIME-rpm-signature.log",
            "seal": "RELEASE-APPROVAL.json",
        }[failure]
        (root / name).write_bytes(b"not the reviewed bytes")
    _run(verify, tmp_path, env, accepted=False)


def test_dispatch_can_stage_but_not_approve_or_publish(tmp_path, staged):
    _, seal, verify, env, root, *_ = staged
    (root / "RELEASE-APPROVAL.json").unlink()
    Path(env["GITHUB_STEP_SUMMARY"]).unlink()
    dispatch = {
        **env,
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_REF_TYPE": "branch",
        "RELEASE_ENV_ID": "",
        "RELEASE_PROTECTION_SHA": "",
    }
    _run(seal, tmp_path, dispatch)
    assert "cannot authorize publication" in Path(env["GITHUB_STEP_SUMMARY"]).read_text()
    assert "openlbm-release-sha256=" not in Path(env["GITHUB_STEP_SUMMARY"]).read_text()
    manifest = get_output(Path(env["GITHUB_OUTPUT"]))["sha256"]
    _run(verify, tmp_path, {**dispatch, "APPROVAL_SHA256": manifest}, accepted=False)


def test_single_owner_requires_explicit_exact_digest_review(tmp_path, staged):
    preflight, seal, verify, env, root, config, approved, fake_gh = staged
    config = copy.deepcopy(config)
    rule = config["protection_rules"][0]
    rule["prevent_self_review"] = False
    rule["reviewers"] = rule["reviewers"][:1]  # personal repo, only actual owner named
    fake_gh(config, [])
    _run(preflight, tmp_path, env)
    protected = get_output(Path(env["GITHUB_OUTPUT"]))
    env.update(
        {
            "RELEASE_ENV_ID": protected["environment_id"],
            "RELEASE_PROTECTION_SHA": protected["protection_sha256"],
        }
    )
    (root / "RELEASE-APPROVAL.json").unlink()
    _run(seal, tmp_path, env)
    env["APPROVAL_SHA256"] = get_output(Path(env["GITHUB_OUTPUT"]))["sha256"]
    owner_review = {
        **approved,
        "user": person(1, "tagger"),
        "comment": f"openlbm-release-sha256={env['APPROVAL_SHA256']}",
    }
    # Same account does not automatically approve: an official, exact digest
    # review at the separate protected deployment is mandatory.
    _run(verify, tmp_path, env, accepted=False)
    fake_gh(config, [{**owner_review, "comment": "old approval for other bytes"}])
    _run(verify, tmp_path, env, accepted=False)
    fake_gh(config, [owner_review])
    _run(verify, tmp_path, env)


def test_fork_dispatch_remains_nonpublishing(tmp_path, staged):
    _, seal, verify, env, root, *_ = staged
    (root / "RELEASE-APPROVAL.json").unlink()
    Path(env["GITHUB_STEP_SUMMARY"]).unlink()
    fork = {
        **env,
        "GITHUB_REPOSITORY": "someone/OpenLBM",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_REF_TYPE": "branch",
        "RELEASE_ENV_ID": "",
        "RELEASE_PROTECTION_SHA": "",
    }
    _run(seal, tmp_path, fork)
    assert "cannot authorize publication" in Path(env["GITHUB_STEP_SUMMARY"]).read_text()
    _run(verify, tmp_path, fork, accepted=False)
