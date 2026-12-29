"""Repair a manylinux wheel and retain exact GNU OpenMP provenance.

The build proof identifies the original RPM and source RPM. Corresponding
source availability/redistribution obligations still require release-owner
verification; this is not a legal conclusion or a substitute for that step.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

from verify_windows_wheel_runtime import require, sha, verify_record

NATIVE = "openlbm/libopenlbm.so"
AVX2_SECTION_NAME = ".text.openlbm.avx2"
_YMM_RE = re.compile(r"\bymm\d+\b")
_FMA_RE = re.compile(r"^vf(?:n)?m(?:add|sub)\d*(?:pd|ps|sd|ss)$")
_INSN_RE = re.compile(r"^\s*([0-9a-f]+):\t[^\t]+\t(.+)$")
_SECTION_RE = re.compile(
    r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)\s+[0-9a-f]+\s+(\S+)"
)
_SYMTAB_RE = re.compile(r"^\s*\[\s*\d+\]\s+\.symtab\b")
IMAGE_X86_64 = (
    "quay.io/pypa/manylinux_2_28_x86_64@sha256:"
    "7d89e036b9493f94a0bb252c1db4ab3f71f5b83874cb274f85b3c40be712f513"
)
# Both glibc 2.17 builds compile here. Only the local conda bundle uses its libgomp.
CENTOS7_IMAGE = (
    "quay.io/pypa/manylinux2014_x86_64@sha256:"
    "f81113e126974508e12937930bb5a5bcee46584068c63bad39b0c2f55b9ed302"
)
CENTOS7_SOURCE_RPM = "gcc-4.8.5-44.el7.src.rpm"
ALMA_LIBGOMP_SHA256 = "870cb1d0abc78ec5a19afbc4d5f30c00c164c17556da0ed44f3af8c927fe5647"
SOURCE_X86_64 = {
    "filename": "gcc-8.5.0-26.el8_10.alma.1.src.rpm",
    "url": "https://ftp.gwdg.de/pub/linux/almalinux-vault/8/BaseOS/Source/Packages/"
    "gcc-8.5.0-26.el8_10.alma.1.src.rpm",
    "sha256": "0911864c260a75ae030f3144616e7e5e1359e04ce1c9730ab83906486e3bc79f",
    "almalinux8_fingerprint": "BC5EDDCADF502C077F1582882AE81E8ACED7258B",
}

COPYING = {
    "GCC-COPYING3": "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903",
    "GCC-COPYING.RUNTIME": "9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74",
}


def run(*command: str) -> str:
    proc = subprocess.run(
        command, check=True, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}
    )
    print("Executed:", " ".join(command))
    if proc.stderr:
        print(proc.stderr, end="")
    print(proc.stdout, end="")
    return proc.stdout


def license_files(z: zipfile.ZipFile):
    for name, digest in COPYING.items():
        members = [n for n in z.namelist() if ".dist-info/licenses/" in n and Path(n).name == name]
        require(
            len(members) == 1 and sha(z.read(members[0])) == digest,
            f"missing or altered GNU license text: {name}",
        )
    require(
        any(".dist-info/licenses/" in n and Path(n).name == "NOTICE" for n in z.namelist()),
        "missing runtime NOTICE",
    )


def _run_quiet(*command: str) -> str:
    proc = subprocess.run(
        command, check=True, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}
    )
    return proc.stdout


def _parse_nm_ranges(nm_out: str) -> list[tuple[int, int, str]]:
    ranges: list[tuple[int, int, str]] = []
    for line in nm_out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[2] in ("T", "W", "t", "w"):
            addr = int(parts[0], 16)
            size = int(parts[1], 16)
            if size > 0:
                ranges.append((addr, addr + size, parts[3]))
    return ranges


def audit_x86_64_isa_isolation(path: Path) -> dict[str, object]:
    """Fail-closed full-section ELF ISA isolation audit for shipped x86-64 libopenlbm.so."""
    readelf = shutil.which("readelf")
    objdump = shutil.which("objdump")
    nm = shutil.which("nm")
    if readelf is None or objdump is None or nm is None:
        raise RuntimeError("x86_64 ISA isolation proof unavailable: missing readelf/objdump/nm")

    sh_out = _run_quiet(readelf, "-SW", str(path))
    exec_sections: dict[str, tuple[int, int]] = {}
    has_symtab = False
    for line in sh_out.splitlines():
        if _SYMTAB_RE.match(line):
            has_symtab = True
        m = _SECTION_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        vaddr = int(m.group(2), 16)
        size = int(m.group(3), 16)
        flags = m.group(4)
        if "X" in flags:
            exec_sections[name] = (vaddr, vaddr + size)

    require(".text" in exec_sections, f"missing .text executable section in {path}")
    require(
        AVX2_SECTION_NAME in exec_sections,
        f"x86_64 ISA isolation proof unavailable: missing dedicated {AVX2_SECTION_NAME} "
        f"section in {path}",
    )
    avx2_start, avx2_end = exec_sections[AVX2_SECTION_NAME]
    require(avx2_end > avx2_start, f"empty {AVX2_SECTION_NAME} section in {path}")

    dynsym_ranges = _parse_nm_ranges(_run_quiet(nm, "-D", "-S", "-C", "--defined-only", str(path)))
    require(bool(dynsym_ranges), f"no exported dynamic function symbols in {path}")

    # Internal AVX2 kernels are intentionally hidden under -fvisibility=hidden.
    # If any avx2 symbol is exported, it must stay within .text.openlbm.avx2, and
    # no non-avx2 exported public symbol may overlap .text.openlbm.avx2.
    avx2_dynsyms = [
        (start, end, name)
        for start, end, name in dynsym_ranges
        if "openlbm::kernels::avx2::" in name
    ]
    misplaced_avx2 = [
        name for start, end, name in avx2_dynsyms if not (avx2_start <= start and end <= avx2_end)
    ]
    require(
        not misplaced_avx2,
        f"exported avx2 symbols outside {AVX2_SECTION_NAME}: {misplaced_avx2[:5]}",
    )
    non_avx2_in_avx2_sec = [
        name
        for start, end, name in dynsym_ranges
        if "openlbm::kernels::avx2::" not in name and start < avx2_end and end > avx2_start
    ]
    require(
        not non_avx2_in_avx2_sec,
        f"non-avx2 symbols placed inside {AVX2_SECTION_NAME}: {non_avx2_in_avx2_sec[:5]}",
    )

    # When pre-strip .symtab is present, also prove all local/global AVX2 kernel
    # symbols reside strictly inside .text.openlbm.avx2 and no baseline/dispatch
    # symbols overlap it.
    if has_symtab:
        symtab_ranges = _parse_nm_ranges(_run_quiet(nm, "-S", "-C", "--defined-only", str(path)))
        avx2_symtab = [
            (start, end, name)
            for start, end, name in symtab_ranges
            if "openlbm::kernels::avx2::" in name
        ]
        require(bool(avx2_symtab), f"no openlbm::kernels::avx2::* symbols in .symtab of {path}")
        misplaced_local_avx2 = [
            name
            for start, end, name in avx2_symtab
            if not (avx2_start <= start and end <= avx2_end)
        ]
        require(
            not misplaced_local_avx2,
            f"symtab avx2 symbols outside {AVX2_SECTION_NAME}: {misplaced_local_avx2[:5]}",
        )
        baseline_in_avx2_sec = [
            name
            for start, end, name in symtab_ranges
            if (
                "openlbm::kernels::baseline::" in name
                or "cpu_supports_avx2_fma" in name
                or "use_avx2_fma" in name
            )
            and start < avx2_end
            and end > avx2_start
        ]
        require(
            not baseline_in_avx2_sec,
            f"baseline/dispatch symbols placed inside {AVX2_SECTION_NAME}: "
            f"{baseline_in_avx2_sec[:5]}",
        )

    section_counts: dict[str, tuple[int, int, int, int]] = {}
    for sec_name in sorted(exec_sections):
        disasm = _run_quiet(objdump, "-d", "-j", sec_name, str(path))
        total = ymm = fma = vex = 0
        for line in disasm.splitlines():
            m = _INSN_RE.match(line)
            if not m:
                continue
            insn = m.group(2).strip()
            if not insn:
                continue
            total += 1
            mnemonic = insn.split()[0]
            if _YMM_RE.search(insn):
                ymm += 1
            if _FMA_RE.match(mnemonic):
                fma += 1
            if mnemonic.startswith("v"):
                vex += 1
        section_counts[sec_name] = (total, ymm, fma, vex)

    leaks = {
        sec: counts
        for sec, counts in section_counts.items()
        if sec != AVX2_SECTION_NAME and any(counts[1:])
    }
    require(
        not leaks,
        f"VEX/YMM/FMA instructions leaked outside {AVX2_SECTION_NAME} in {path}: {leaks}",
    )

    text_total = section_counts[".text"][0]
    require(text_total > 0, f"expected executable instructions in .text of {path}")

    avx2_total, avx2_ymm, avx2_fma, _ = section_counts[AVX2_SECTION_NAME]
    require(
        avx2_total > 0 and avx2_ymm > 0 and avx2_fma > 0,
        f"expected YMM+FMA instructions in {AVX2_SECTION_NAME}, "
        f"got {section_counts[AVX2_SECTION_NAME]}",
    )
    summary = {
        "avx2_section": AVX2_SECTION_NAME,
        "exec_sections": sorted(exec_sections),
        "avx2_instructions": avx2_total,
        "avx2_ymm_instructions": avx2_ymm,
        "avx2_fma_instructions": avx2_fma,
        "non_avx2_leaks": 0,
    }
    print(f"Verified x86_64 ISA isolation on {path.name}: {summary}")
    return summary


def inspect_elf(path: Path, architecture: str):
    output = run("readelf", "-h", "-d", "-V", str(path))
    machine = "Advanced Micro Devices X86-64" if architecture == "x86_64" else "AArch64"
    require(
        re.search(rf"Machine:\s+{re.escape(machine)}", output),
        f"unexpected ELF architecture: {path}",
    )
    require("GLIBC_PRIVATE" not in output, "private GLIBC symbol is not portable")
    versions = [
        tuple(map(int, v.split("."))) for v in re.findall(r"Name: GLIBC_(\d+(?:\.\d+)+)", output)
    ]
    require(all(v <= (2, 28) for v in versions), "GLIBC symbol exceeds manylinux_2_28")
    needed = re.findall(r"\(NEEDED\).*?Shared library: \[([^\]]+)\]", output)
    rpath = re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^\]]+)\]", output)
    result: dict[str, object] = {
        "needed": sorted(needed),
        "rpath": rpath,
        "glibc_max": list(max(versions, default=(0, 0))),
    }
    if architecture == "x86_64" and path.name == Path(NATIVE).name:
        result["isa_isolation"] = audit_x86_64_isa_isolation(path)
    return result


def inspected_archive(path: Path, architecture: str):
    with (
        zipfile.ZipFile(path) as z,
        tempfile.TemporaryDirectory(prefix="openlbm-elf-check-") as temp,
    ):
        verify_record(z)
        license_files(z)
        libraries = [
            n
            for n in z.namelist()
            if n == NATIVE or ".so" in Path(n).name or n.endswith((".dll", ".pyd"))
        ]
        runtimes = [
            n
            for n in libraries
            if re.fullmatch(r"openlbm\.libs/libgomp-[0-9a-f]+\.so\.1(?:\.\d+)*", n)
        ]
        require(
            len(libraries) == 2 and NATIVE in libraries and len(runtimes) == 1,
            "unexpected repaired Linux library inventory",
        )
        runtime = runtimes[0]
        compiled = {}
        for member in libraries:
            target = Path(temp) / Path(member).name
            data = z.read(member)
            target.write_bytes(data)
            compiled[member] = {"sha256": sha(data), **inspect_elf(target, architecture)}
        require(
            Path(runtime).name in compiled[NATIVE]["needed"],
            "repaired native does not link its own libgomp",
        )
        require(
            "$ORIGIN/../openlbm.libs" in compiled[NATIVE]["rpath"],
            "missing expected relative wheel RPATH",
        )
    return runtime, compiled


def original_runtime(wheel: Path):
    with (
        zipfile.ZipFile(wheel) as z,
        tempfile.TemporaryDirectory(prefix="openlbm-gomp-origin-") as temp,
    ):
        verify_record(z)
        license_files(z)
        core = Path(temp) / "libopenlbm.so"
        core.write_bytes(z.read(NATIVE))
        links = run("ldd", str(core))
        paths = re.findall(r"libgomp\.so\.1\s+=>\s+(/\S+)\s+\(", links)
        require(len(paths) == 1, "missing/ambiguous original libgomp runtime dependency")
        runtime = Path(paths[0]).resolve()
        require(runtime.is_file(), "linked original libgomp not found")
        rpm = (
            run(
                "rpm",
                "-qf",
                "--queryformat",
                "%{NAME}\t%{VERSION}\t%{RELEASE}\t%{ARCH}\t%{SOURCERPM}\t%{LICENSE}\t%{VENDOR}\\n",
                str(runtime),
            )
            .strip()
            .split("\t")
        )
        require(
            len(rpm) == 7 and all(rpm) and rpm[4].endswith(".src.rpm"),
            "cannot establish exact original runtime RPM/source RPM",
        )
        return {
            "path": str(runtime),
            "sha256": sha(runtime.read_bytes()),
            "rpm": dict(
                zip(
                    ("name", "version", "release", "arch", "source_rpm", "license", "vendor"),
                    rpm,
                    strict=True,
                )
            ),
        }


def rewrite_with_proof(repaired: Path, final: Path, proof):
    with (
        zipfile.ZipFile(repaired) as source,
        zipfile.ZipFile(final, "x", compression=zipfile.ZIP_DEFLATED) as out,
    ):
        verify_record(source)
        records = [n for n in source.namelist() if n.endswith(".dist-info/RECORD")]
        rec = records[0]
        proof_name = rec.removesuffix("RECORD") + "linux-runtime-provenance.json"
        require(proof_name not in source.namelist(), "unexpected existing Linux provenance member")
        rows = []
        for info in source.infolist():
            if info.filename == rec:
                continue
            data = source.read(info.filename)
            out.writestr(info, data)
            if not info.is_dir():
                rows.append(
                    (
                        info.filename,
                        "sha256="
                        + base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                        .decode()
                        .rstrip("="),
                        str(len(data)),
                    )
                )
        data = (json.dumps(proof, indent=2, sort_keys=True) + "\n").encode()
        out.writestr(proof_name, data)
        rows.append(
            (
                proof_name,
                "sha256="
                + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("="),
                str(len(data)),
            )
        )
        rows.append((rec, "", ""))
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerows(rows)
        out.writestr(rec, buffer.getvalue().encode())


def wheel_suffix(architecture: str, *, centos7: bool, manylinux2014: bool = False) -> str:
    require(not (centos7 and manylinux2014), "conflicting Linux build policies")
    if centos7 or manylinux2014:
        require(architecture == "x86_64", "CentOS 7 builds require x86_64")
        if manylinux2014:
            return "-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
        return "-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
    return f"-py3-none-manylinux_2_28_{architecture}.whl"


def verify_manylinux2014_metadata(z: zipfile.ZipFile):
    """Reject an offline-only build or incorrect pip target under the release filename."""
    members = [name for name in z.namelist() if name.endswith(".dist-info/METADATA")]
    require(len(members) == 1, "missing unique manylinux2014 package metadata")
    metadata = BytesParser().parsebytes(z.read(members[0]))
    dependencies = {d for d in metadata.get_all("Requires-Dist", []) if ";" not in d}
    require(
        metadata.get_all("Requires-Python") == ["<3.14,>=3.10"]
        and dependencies
        == {
            "numpy<2.3,>=1.24",
            "netCDF4<=1.7.2,>=1.6",
            "cftime<=1.6.5,>=1.6.2",
            "pandas<=2.3.2,>=2.1",
            "xarray>=2023.1",
        },
        "unexpected manylinux2014 pip requirements",
    )
    tags = BytesParser().parsebytes(z.read(members[0].removesuffix("METADATA") + "WHEEL"))
    require(
        sorted(tags.get_all("Tag", []))
        == ["py3-none-manylinux2014_x86_64", "py3-none-manylinux_2_17_x86_64"],
        "unexpected internal manylinux2014 wheel tags",
    )


def verify_final(wheel: Path, *, centos7: bool = False, manylinux2014: bool = False):
    with zipfile.ZipFile(wheel) as z:
        verify_record(z)
        members = [
            n for n in z.namelist() if n.endswith(".dist-info/linux-runtime-provenance.json")
        ]
        require(len(members) == 1, "missing exact Linux runtime source/repair proof")
        proof = json.loads(z.read(members[0]))
        require(proof.get("schema_version") == 1, "unknown Linux provenance schema")
        architecture = proof.get("architecture")
        require(architecture in ("x86_64", "aarch64"), "unexpected Linux wheel architecture")
        require(
            wheel.name.endswith(
                wheel_suffix(architecture, centos7=centos7, manylinux2014=manylinux2014)
            ),
            "unexpected final manylinux wheel tag",
        )
        origin = proof["original_libgomp"]
        require(
            re.fullmatch(r"[0-9a-f]{64}", origin["sha256"])
            and origin["rpm"]["source_rpm"].endswith(".src.rpm"),
            "unverified original libgomp source RPM",
        )
        if centos7:
            require(
                proof["image_ref"] == CENTOS7_IMAGE
                and origin["rpm"]["source_rpm"] == CENTOS7_SOURCE_RPM
                and "corresponding_source" not in proof,
                "unexpected CentOS 7 runtime provenance",
            )
        elif architecture == "x86_64":
            require(proof["image_ref"] == IMAGE_X86_64, "unexpected manylinux image provenance")
            require(
                origin["rpm"]["source_rpm"] == SOURCE_X86_64["filename"]
                and proof.get("corresponding_source") == SOURCE_X86_64,
                "unexpected exact libgomp corresponding source identity",
            )
            if manylinux2014:
                require(
                    proof.get("build_image_ref") == CENTOS7_IMAGE
                    and origin["sha256"] == ALMA_LIBGOMP_SHA256,
                    "unexpected manylinux2014 compiler image or libgomp",
                )
                verify_manylinux2014_metadata(z)
    runtime, elf = inspected_archive(wheel, architecture)
    if centos7 or manylinux2014:
        for member, info in elf.items():
            require(
                (0, 0) < tuple(info["glibc_max"]) <= (2, 17),
                f"{member} lacks a valid glibc baseline for manylinux_2_17",
            )
    require(
        proof["runtime_member"] == runtime and proof["elf"] == elf,
        "repaired Linux ELF provenance mismatch",
    )
    print(
        "Linux wheel source/ELF/license/RECORD verified:",
        json.dumps(proof, indent=2),
        "wheel SHA256",
        sha(wheel.read_bytes()),
    )


def repair(wheel: Path, dest: Path, *, centos7: bool = False, manylinux2014: bool = False):
    architecture = platform.machine()
    require(
        architecture in ("x86_64", "aarch64"), "unsupported Linux architecture for verified repair"
    )
    suffix = wheel_suffix(architecture, centos7=centos7, manylinux2014=manylinux2014)
    origin = original_runtime(wheel)
    if architecture == "x86_64":
        expected_source = CENTOS7_SOURCE_RPM if centos7 else SOURCE_X86_64["filename"]
        require(
            origin["rpm"]["source_rpm"] == expected_source,
            "different GNU runtime source requires review",
        )
    run("auditwheel", "show", str(wheel))
    version = run("auditwheel", "--version").strip()
    with tempfile.TemporaryDirectory(prefix="openlbm-auditwheel-") as temp:
        plat = ("--plat", "manylinux_2_17_x86_64") if centos7 or manylinux2014 else ()
        run("auditwheel", "repair", *plat, "-w", temp, str(wheel))
        outputs = list(Path(temp).glob("openlbm-*.whl"))
        require(len(outputs) == 1, "expected one repaired manylinux wheel")
        repaired = outputs[0]
        require(
            repaired.name.endswith(suffix),
            "unexpected repaired wheel tag",
        )
        runtime, elf = inspected_archive(repaired, architecture)
        proof = {
            "schema_version": 1,
            "architecture": architecture,
            "image_ref": IMAGE_X86_64
            if architecture == "x86_64"
            else "manylinux_2_28_aarch64 (local dev, not formal release)",
            "auditwheel_version": version,
            "raw_wheel_sha256": sha(wheel.read_bytes()),
            "auditwheel_output_sha256_before_notices": sha(repaired.read_bytes()),
            "original_libgomp": origin,
            "runtime_member": runtime,
            "elf": elf,
            "license_text_source": "https://github.com/gcc-mirror/gcc/tree/7c682eb0562d2a1ac21dc78f4256614826908679",
        }
        if centos7:
            proof["image_ref"] = CENTOS7_IMAGE
        elif architecture == "x86_64":
            proof["corresponding_source"] = SOURCE_X86_64
            if manylinux2014:
                proof["build_image_ref"] = CENTOS7_IMAGE
        dest.mkdir(parents=True, exist_ok=True)
        final = dest / repaired.name
        rewrite_with_proof(repaired, final, proof)
        run("auditwheel", "show", str(final))
        verify_final(final, centos7=centos7, manylinux2014=manylinux2014)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--dest-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--centos7", action="store_true", help="Use the local x86-64 glibc 2.17 build policy"
    )
    policy.add_argument(
        "--manylinux2014", action="store_true", help="Verify the glibc 2.17 PyPI release build"
    )
    args = parser.parse_args()
    if args.verify_only:
        verify_final(args.wheel.resolve(), centos7=args.centos7, manylinux2014=args.manylinux2014)
    else:
        require(args.dest_dir is not None, "repair requires destination")
        repair(
            args.wheel.resolve(),
            args.dest_dir.resolve(),
            centos7=args.centos7,
            manylinux2014=args.manylinux2014,
        )


if __name__ == "__main__":
    main()
