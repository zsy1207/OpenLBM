"""Synthetic archive-provenance controls; actual repair runs on official image in CI."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/scripts/repair_manylinux_wheel.py"
NATIVE = "openlbm/libopenlbm.so"
RUNTIME = "openlbm.libs/libgomp-deadbeef.so.1.0.0"


def _load(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("repair_manylinux_wheel", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _archive(path, *, notice=True, extra=False, metadata=None, tags=None):
    files = {NATIVE: b"core", RUNTIME: b"runtime"}
    prefix = "openlbm-0.1.0.dist-info/"
    for name in ("GCC-COPYING3", "GCC-COPYING.RUNTIME"):
        files[prefix + "licenses/licenses/" + name] = (ROOT / "licenses" / name).read_bytes()
    if notice:
        files[prefix + "licenses/NOTICE"] = (ROOT / "NOTICE").read_bytes()
    if extra:
        files["openlbm/surprise.so"] = b"unexpected"
    if metadata is not None:
        files[prefix + "METADATA"] = metadata
    if tags is not None:
        files[prefix + "WHEEL"] = tags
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
    record = prefix + "RECORD"
    writer.writerow([record, "", ""])
    files[record] = rows.getvalue().encode()
    with zipfile.ZipFile(path, "x") as z:
        for name, data in files.items():
            z.writestr(name, data)


def _mock_elf(module, monkeypatch, *, core_glibc=(2, 14), omp_glibc=(2, 17)):
    def inspect(path, arch):
        assert arch == "x86_64"
        if path.name == "libopenlbm.so":
            return {
                "needed": [Path(RUNTIME).name],
                "rpath": ["$ORIGIN/../openlbm.libs"],
                "glibc_max": list(core_glibc),
            }
        return {"needed": ["libc.so.6"], "rpath": [], "glibc_max": list(omp_glibc)}

    monkeypatch.setattr(module, "inspect_elf", inspect)


def test_linux_provenance_repack_record_and_verify(tmp_path, monkeypatch):
    module = _load(monkeypatch)
    _mock_elf(module, monkeypatch)
    raw = tmp_path / "auditwheel.whl"
    _archive(raw)
    member, elf = module.inspected_archive(raw, "x86_64")
    proof = {
        "schema_version": 1,
        "architecture": "x86_64",
        "image_ref": module.IMAGE_X86_64,
        "original_libgomp": {
            "sha256": _sha(b"runtime"),
            "rpm": {"source_rpm": module.SOURCE_X86_64["filename"]},
        },
        "runtime_member": member,
        "elf": elf,
        "corresponding_source": module.SOURCE_X86_64,
    }
    repaired = tmp_path / "openlbm-0.1.0-py3-none-manylinux_2_28_x86_64.whl"
    module.rewrite_with_proof(raw, repaired, proof)
    module.verify_final(repaired)
    with pytest.raises(RuntimeError, match="unexpected final manylinux wheel tag"):
        module.verify_final(repaired, centos7=True)
    proof["elf"][NATIVE]["sha256"] = "0" * 64
    bad = tmp_path / "bad" / repaired.name
    bad.parent.mkdir()
    module.rewrite_with_proof(raw, bad, proof)
    with pytest.raises(RuntimeError, match="ELF provenance mismatch"):
        module.verify_final(bad)


def _centos7_wheel(module, tmp_path):
    raw = tmp_path / "auditwheel.whl"
    _archive(raw)
    member, elf = module.inspected_archive(raw, "x86_64")
    proof = {
        "schema_version": 1,
        "architecture": "x86_64",
        "image_ref": module.CENTOS7_IMAGE,
        "original_libgomp": {
            "sha256": _sha(b"runtime"),
            "rpm": {"source_rpm": module.CENTOS7_SOURCE_RPM},
        },
        "runtime_member": member,
        "elf": elf,
    }
    wheel = tmp_path / "openlbm-1.0.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
    module.rewrite_with_proof(raw, wheel, proof)
    return wheel, raw, proof


def test_centos7_provenance_is_separate_from_release(tmp_path, monkeypatch):
    module = _load(monkeypatch)
    _mock_elf(module, monkeypatch)
    wheel, raw, proof = _centos7_wheel(module, tmp_path)
    module.verify_final(wheel, centos7=True)
    with pytest.raises(RuntimeError, match="unexpected final manylinux wheel tag"):
        module.verify_final(wheel)

    # A matching record and ELF inventory cannot make an EL8 source valid for EL7.
    proof["original_libgomp"]["rpm"]["source_rpm"] = module.SOURCE_X86_64["filename"]
    wrong = tmp_path / "other" / wheel.name
    wrong.parent.mkdir()
    module.rewrite_with_proof(raw, wrong, proof)
    with pytest.raises(RuntimeError, match="CentOS 7 runtime provenance"):
        module.verify_final(wrong, centos7=True)


@pytest.mark.parametrize("field", ["core_glibc", "omp_glibc"])
@pytest.mark.parametrize("version", [(2, 18), (0, 0)])
def test_centos7_requires_proven_glibc_compatibility(tmp_path, monkeypatch, field, version):
    module = _load(monkeypatch)
    _mock_elf(module, monkeypatch, **{field: version})
    wheel, _, _ = _centos7_wheel(module, tmp_path)
    with pytest.raises(RuntimeError, match="manylinux_2_17"):
        module.verify_final(wheel, centos7=True)


@pytest.mark.parametrize(
    "fault,message",
    [
        (None, None),
        ("compiler", "compiler image or libgomp"),
        ("runtime", "compiler image or libgomp"),
        ("source", "corresponding source identity"),
        ("core_glibc", "glibc baseline"),
        ("omp_glibc", "glibc baseline"),
        ("python", "pip requirements"),
        ("netcdf4", "pip requirements"),
        ("tags", "internal manylinux2014 wheel tags"),
    ],
)
def test_manylinux2014_pypi_proof(tmp_path, monkeypatch, fault, message):
    module = _load(monkeypatch)
    versions = {fault: (2, 18)} if fault in ("core_glibc", "omp_glibc") else {}
    _mock_elf(module, monkeypatch, **versions)
    raw = tmp_path / "auditwheel.whl"
    metadata = (
        b"Requires-Python: <3.14,>=3.10\n"
        b"Requires-Dist: numpy<2.3,>=1.24\n"
        b"Requires-Dist: netCDF4<=1.7.2,>=1.6\n"
        b"Requires-Dist: cftime<=1.6.5,>=1.6.2\n"
        b"Requires-Dist: pandas<=2.3.2,>=2.1\n"
        b"Requires-Dist: xarray>=2023.1\n"
    )
    if fault == "python":
        metadata = metadata.replace(b"<3.14,", b"")
    if fault == "netcdf4":
        metadata = metadata.replace(b"<=1.7.2,", b"")
    tags = b"Tag: py3-none-manylinux2014_x86_64\nTag: py3-none-manylinux_2_17_x86_64\n"
    if fault == "tags":
        tags = tags.replace(b"2_17", b"2_28")
    _archive(raw, metadata=metadata, tags=tags)
    member, elf = module.inspected_archive(raw, "x86_64")
    proof = {
        "schema_version": 1,
        "architecture": "x86_64",
        "image_ref": module.IMAGE_X86_64,
        "build_image_ref": module.IMAGE_X86_64 if fault == "compiler" else module.CENTOS7_IMAGE,
        "original_libgomp": {
            "sha256": "0" * 64 if fault == "runtime" else module.ALMA_LIBGOMP_SHA256,
            "rpm": {"source_rpm": module.SOURCE_X86_64["filename"]},
        },
        "runtime_member": member,
        "elf": elf,
        "corresponding_source": None if fault == "source" else module.SOURCE_X86_64,
    }
    wheel = tmp_path / "openlbm-0.1.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    module.rewrite_with_proof(raw, wheel, proof)
    if message:
        with pytest.raises(RuntimeError, match=message):
            module.verify_final(wheel, manylinux2014=True)
        return
    module.verify_final(wheel, manylinux2014=True)
    for policy in ({}, {"centos7": True}):
        with pytest.raises(RuntimeError, match="unexpected final manylinux wheel tag"):
            module.verify_final(wheel, **policy)
    with pytest.raises(RuntimeError, match="conflicting Linux build policies"):
        module.verify_final(wheel, centos7=True, manylinux2014=True)


@pytest.mark.parametrize(
    "notice,extra,message",
    [
        (False, False, "missing runtime NOTICE"),
        (True, True, "unexpected repaired Linux library inventory"),
    ],
)
def test_linux_provenance_rejects_missing_license_or_extra_elf(
    tmp_path, monkeypatch, notice, extra, message
):
    module = _load(monkeypatch)
    _mock_elf(module, monkeypatch)
    archive = tmp_path / "bad.whl"
    _archive(archive, notice=notice, extra=extra)
    with pytest.raises(RuntimeError, match=message):
        module.inspected_archive(archive, "x86_64")


def test_official_license_checkout_bytes_and_autocrlf(tmp_path, monkeypatch):
    module = _load(monkeypatch)
    attrs = (ROOT / ".gitattributes").read_bytes()
    for name, digest in module.COPYING.items():
        data = (ROOT / "licenses" / name).read_bytes()
        assert _sha(data) == digest
        assert f"/licenses/{name} -text".encode() in attrs
        assert _sha(data.replace(b"\n", b"\r\n")) != digest
    git = shutil.which("git")
    if git is None:
        # Exact source byte/hash checks above always execute, even in an sdist.
        return
    source = tmp_path / "source"
    source.mkdir()
    (source / "licenses").mkdir()
    (source / ".gitattributes").write_bytes(attrs)
    for name in module.COPYING:
        (source / "licenses" / name).write_bytes((ROOT / "licenses" / name).read_bytes())

    def g(repo, *args):
        return subprocess.run(
            [git, "-C", str(repo), *args], check=True, capture_output=True, text=True
        )

    g(source, "init", "--quiet")
    g(source, "config", "core.autocrlf", "false")
    g(source, "add", ".gitattributes", "licenses")
    g(
        source,
        "-c",
        "user.name=OpenLBM Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--quiet",
        "-m",
        "fixture",
    )
    target = tmp_path / "checkout"
    g(tmp_path, "clone", "--quiet", "-c", "core.autocrlf=true", str(source), str(target))
    for name, digest in module.COPYING.items():
        assert _sha((target / "licenses" / name).read_bytes()) == digest
        assert "text: unset" in g(target, "check-attr", "text", "--", f"licenses/{name}").stdout


def test_release_audit_x86_64_isa_isolation_fail_closed(tmp_path, monkeypatch):
    module = _load(monkeypatch)
    fake_so = tmp_path / "libopenlbm.so"
    fake_so.write_bytes(b"\x7fELF")

    # Missing binutils must fail closed rather than silently skipping the release audit.
    monkeypatch.setattr(module.shutil, "which", lambda tool: None)
    with pytest.raises(RuntimeError, match="ISA isolation proof unavailable: missing readelf"):
        module.audit_x86_64_isa_isolation(fake_so)

    # Missing dedicated .text.openlbm.avx2 section must fail closed.
    monkeypatch.setattr(module.shutil, "which", lambda tool: f"/usr/bin/{tool}")
    monkeypatch.setattr(
        module,
        "_run_quiet",
        lambda *cmd: "  [14] .text PROGBITS 0000000000001000 001000 000100 00 AX 0 0 16\n",
    )
    with pytest.raises(RuntimeError, match=r"missing dedicated \.text\.openlbm\.avx2"):
        module.audit_x86_64_isa_isolation(fake_so)

    # Hidden-visibility stripped DSO (only public symbols in .dynsym, zero exported
    # openlbm::kernels::avx2::* symbols, and YMM+FMA confined to .text.openlbm.avx2)
    # must pass without requiring private kernels to be exported.
    def _hidden_clean_run(*cmd):
        tool = Path(cmd[0]).name
        if tool == "readelf":
            return (
                "  [14] .text PROGBITS 0000000000001000 001000 000100 00 AX 0 0 16\n"
                "  [15] .text.openlbm.avx2 PROGBITS 0000000000002000 002000 000100 00 AX 0 0 16\n"
            )
        if tool == "nm":
            return "0000000000001000 0000000000000040 T openlbm_create\n"
        if tool == "objdump":
            sec = cmd[3]
            if sec == ".text":
                return "  1000:\t48 89 e5\tmov %rsp,%rbp\n"
            return (
                "  2000:\tc5 fc 28 00\tvmovaps (%rax),%ymm0\n"
                "  2004:\tc4 e2 e5 b8 c1\tvfmadd231pd %ymm1,%ymm3,%ymm0\n"
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(module, "_run_quiet", _hidden_clean_run)
    hidden_summary = module.audit_x86_64_isa_isolation(fake_so)
    assert hidden_summary["avx2_section"] == ".text.openlbm.avx2"
    assert hidden_summary["non_avx2_leaks"] == 0
    assert hidden_summary["avx2_ymm_instructions"] == 2
    assert hidden_summary["avx2_fma_instructions"] == 1

    # Non-AVX2 exported public symbol overlapping .text.openlbm.avx2 must fail closed.
    def _overlap_run(*cmd):
        if Path(cmd[0]).name == "nm":
            return "0000000000002000 0000000000000040 T openlbm_create\n"
        return _hidden_clean_run(*cmd)

    monkeypatch.setattr(module, "_run_quiet", _overlap_run)
    with pytest.raises(RuntimeError, match="non-avx2 symbols placed inside"):
        module.audit_x86_64_isa_isolation(fake_so)

    # Any VEX/YMM/FMA instruction leaked into .text must fail closed.
    def _leaked_run(*cmd):
        tool = Path(cmd[0]).name
        if tool == "readelf":
            return (
                "  [14] .text PROGBITS 0000000000001000 001000 000100 00 AX 0 0 16\n"
                "  [15] .text.openlbm.avx2 PROGBITS 0000000000002000 002000 000100 00 AX 0 0 16\n"
            )
        if tool == "nm":
            return "0000000000001000 0000000000000040 T openlbm_create\n"
        if tool == "objdump":
            sec = cmd[3]
            if sec == ".text":
                return "  1000:\tc5 fc 28 00\tvmovaps (%rax),%ymm0\n"
            return (
                "  2000:\tc5 fc 28 00\tvmovaps (%rax),%ymm0\n"
                "  2004:\tc4 e2 e5 b8 c1\tvfmadd231pd %ymm1,%ymm3,%ymm0\n"
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(module, "_run_quiet", _leaked_run)
    with pytest.raises(RuntimeError, match="VEX/YMM/FMA instructions leaked outside"):
        module.audit_x86_64_isa_isolation(fake_so)


def test_release_audit_x86_64_isa_isolation_on_stripped_dso(tmp_path, monkeypatch):
    import platform
    import sys

    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        pytest.skip("Linux x86-64 ELF audit test")
    if any(shutil.which(t) is None for t in ("readelf", "objdump", "nm", "strip")):
        pytest.skip("binutils not available")

    import openlbm

    module = _load(monkeypatch)
    loaded = Path(openlbm.find_library())
    stripped = tmp_path / loaded.name
    shutil.copy2(loaded, stripped)
    subprocess.run(["strip", "--strip-all", str(stripped)], check=True)
    summary = module.audit_x86_64_isa_isolation(stripped)
    assert summary["avx2_section"] == ".text.openlbm.avx2"
    assert summary["non_avx2_leaks"] == 0
    assert summary["avx2_ymm_instructions"] > 0
    assert summary["avx2_fma_instructions"] > 0
