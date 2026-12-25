"""Platform-independent negatives for exact Windows no-mangle archive proof."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/verify_windows_wheel_runtime.py"
NATIVE = "openlbm/openlbm.dll"
RUNTIMES = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll")


def _load():
    spec = importlib.util.spec_from_file_location("verify_windows_wheel_runtime", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _make_case(tmp_path: Path, *, mangled: bool = False):
    wheel = tmp_path / "openlbm-0.1.0-py3-none-win_amd64.whl"
    proof = tmp_path / "proof.json"
    notice = (SCRIPT.parents[2] / "NOTICE").read_bytes()
    files = {
        "openlbm/__init__.py": b"# start delvewheel patch\n",
        NATIVE: b"native",
        "openlbm-0.1.0.dist-info/licenses/NOTICE": notice,
    }
    for name in RUNTIMES:
        member = "openlbm.libs/" + (
            "vcomp140-deadbeef.dll" if mangled and name == "vcomp140.dll" else name
        )
        files[member] = name.encode()
    rec = "openlbm-0.1.0.dist-info/RECORD"
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    for name, data in files.items():
        writer.writerow(
            [
                name,
                "sha256="
                + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("="),
                len(data),
            ]
        )
    writer.writerow([rec, "", ""])
    files[rec] = rows.getvalue().encode()
    with zipfile.ZipFile(wheel, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    spec = {
        "schema_version": 1,
        "raw_linker": [14, 44],
        "toolset": "14.44.35207",
        "compilers": {
            "cl.exe": {"file_version": [19, 44, 35230, 0], "sha256": "a" * 64},
            "link.exe": {"file_version": [14, 44, 35230, 0], "sha256": "b" * 64},
        },
        "repaired_sha256": _sha(wheel.read_bytes()),
        "native_sha256": _sha(files[NATIVE]),
        "notice_sha256": _sha(notice),
        "vendored_redist_bytes": "exact unmodified",
        "redist": {
            name: {"sha256": _sha(name.encode()), "version": [14, 44, 35211, 0]}
            for name in RUNTIMES
        },
        "iat": {
            NATIVE: {
                "size_of_image": 4096,
                "imports": {name: [8 * (i + 1)] for i, name in enumerate(RUNTIMES)},
            },
            **{"openlbm.libs/" + name: {"size_of_image": 4096, "imports": {}} for name in RUNTIMES},
        },
    }
    proof.write_text(json.dumps(spec), encoding="utf-8")
    return wheel, proof, spec


def _fixture_pe_verifier(monkeypatch, spec):
    # Synthetic wheel bytes test the archive/schema logic without checking in PE binaries.
    # The real gate separately reparses all exact Windows PE members using pinned pefile.
    import copy

    module = _load()
    immutable = copy.deepcopy(spec)

    def parse(data, *, native, expected_name=None):
        if native:
            return immutable["iat"][NATIVE], immutable["raw_linker"]
        name = data.decode()
        assert expected_name == name
        return immutable["iat"]["openlbm.libs/" + name], immutable["redist"][name]["version"]

    monkeypatch.setattr(module, "parse_pe_evidence", parse)
    return module


def test_exact_unmodified_archive_proof(tmp_path: Path, monkeypatch):
    wheel, proof, spec = _make_case(tmp_path)
    assert _fixture_pe_verifier(monkeypatch, spec).validate_archive(wheel, proof) == spec


@pytest.mark.parametrize(
    "problem,expected",
    [
        ("wheel-hash", "repaired wheel SHA-256 mismatch"),
        ("notice-hash", "missing or changed Microsoft runtime NOTICE"),
        ("redist-hash", "official redist SHA-256 mismatch"),
        ("old-toolset", "invalid stable MSVC repair proof"),
        ("mixed-version", "mixed redist DLL versions"),
        ("bundled-old-patch", "FileVersion older than selected toolset release"),
        ("incomplete-iat", "native runtime IAT proof is incomplete"),
        ("out-of-range-slot", "invalid IAT slot"),
        ("duplicated-slot", "duplicate IAT slot"),
        ("replaced-in-bounds-slot", "actual native PE IAT/linker does not match proof"),
    ],
)
def test_proof_fails_closed(tmp_path: Path, monkeypatch, problem: str, expected: str):
    wheel, proof, spec = _make_case(tmp_path)
    module = _fixture_pe_verifier(monkeypatch, spec)
    if problem == "wheel-hash":
        spec["repaired_sha256"] = "0" * 64
    elif problem == "notice-hash":
        spec["notice_sha256"] = "0" * 64
    elif problem == "redist-hash":
        spec["redist"]["vcomp140.dll"]["sha256"] = "0" * 64
    elif problem == "old-toolset":
        spec["raw_linker"] = [14, 52]
    elif problem == "mixed-version":
        spec["redist"]["vcomp140.dll"]["version"] = [14, 44, 35210, 0]
    elif problem == "bundled-old-patch":
        for item in spec["redist"].values():
            item["version"] = [14, 44, 35206, 0]
    elif problem == "incomplete-iat":
        del spec["iat"][NATIVE]["imports"]["vcomp140.dll"]
    elif problem == "out-of-range-slot":
        spec["iat"][NATIVE]["imports"]["vcomp140.dll"] = [4096]
    elif problem == "duplicated-slot":
        spec["iat"][NATIVE]["imports"]["vcomp140.dll"] = [8]
    elif problem == "replaced-in-bounds-slot":
        spec["iat"][NATIVE]["imports"]["vcomp140.dll"] = [64]
    proof.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(RuntimeError, match=expected):
        module.validate_archive(wheel, proof)


def test_old_mangled_runtime_archive_rejected(tmp_path: Path):
    wheel, proof, _ = _make_case(tmp_path, mangled=True)
    with pytest.raises(RuntimeError, match="exact Windows runtime DLL inventory"):
        _load().validate_archive(wheel, proof)


def test_fake_pe_rejected_by_real_parser_when_available(tmp_path: Path):
    pytest.importorskip("pefile")
    wheel, proof, _ = _make_case(tmp_path)
    with pytest.raises(RuntimeError, match="invalid PE member"):
        _load().validate_archive(wheel, proof)


@pytest.mark.parametrize("location", ["system", "python"])
def test_signed_compatible_external_crt(tmp_path: Path, location: str):
    m = _load()
    system = tmp_path / "System32"
    python = tmp_path / "Python"
    system.mkdir()
    python.mkdir()
    path = (system if location == "system" else python) / "msvcp140.dll"
    path.touch()
    signature = {
        "status": "Valid",
        "subject": "CN=Microsoft Windows Software Compatibility Publisher, O=Microsoft Corporation, C=US",
        "thumbprint": "a" * 40,
    }
    m.validate_external_evidence(
        "msvcp140.dll", path, [14, 52, 37029, 0], [14, 44, 35211, 0], signature, system, python
    )


@pytest.mark.parametrize(
    "problem,expected",
    [
        ("outdated", "older than selected"),
        ("older-patch", "older than selected"),
        ("major", "older than selected"),
        ("unsigned", "untrusted Microsoft Authenticode"),
        ("wrong-organization", "untrusted Microsoft Authenticode"),
        ("wrong-thumbprint", "missing trusted signer fingerprint"),
        ("other-path", "untrusted location"),
        ("nested-path", "untrusted location"),
        ("wrong-name", "not allowed"),
        ("vcomp", "not allowed"),
    ],
)
def test_external_runtime_policy_rejects_unverified_runtime(
    tmp_path: Path, problem: str, expected: str
):
    m = _load()
    system = tmp_path / "System32"
    python = tmp_path / "Python"
    system.mkdir()
    python.mkdir()
    name = "msvcp140.dll"
    path = system / name
    version = [14, 52, 37029, 0]
    signature = {
        "status": "Valid",
        "subject": "CN=Microsoft Windows Software Compatibility Publisher, O=Microsoft Corporation, C=US",
        "thumbprint": "a" * 40,
    }
    if problem == "outdated":
        version = [14, 43, 99999, 0]
    elif problem == "older-patch":
        version = [14, 44, 35210, 0]
    elif problem == "major":
        version = [15, 0, 0, 0]
    elif problem == "unsigned":
        signature["status"] = "NotSigned"
    elif problem == "wrong-organization":
        signature["subject"] = (
            "CN=Microsoft Windows Software Compatibility Publisher, O=Impostor, C=US"
        )
    elif problem == "wrong-thumbprint":
        signature["thumbprint"] = "invalid"
    elif problem == "other-path":
        path = tmp_path / name
    elif problem == "nested-path":
        (python / "site-packages").mkdir()
        path = python / "site-packages" / name
    elif problem == "wrong-name":
        path = system / "imposter.dll"
    elif problem == "vcomp":
        name = "vcomp140.dll"
        path = system / name
    path.touch()
    with pytest.raises(RuntimeError, match=expected):
        m.validate_external_evidence(
            name, path, version, [14, 44, 35211, 0], signature, system, python
        )


def test_mixed_verified_crt_family_reported_not_silently_guaranteed(capsys):
    m = _load()
    m.check_bound_version(
        "msvcp140.dll",
        [14, 52, 37029, 0],
        "vcruntime140.dll",
        [14, 44, 35211, 0],
        [14, 44, 35211, 0],
    )
    assert "empirical test only" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="older than selected OpenLBM runtime"):
        m.check_bound_version(
            "msvcp140.dll",
            [14, 52, 37029, 0],
            "vcruntime140.dll",
            [14, 43, 1, 0],
            [14, 44, 35211, 0],
        )
