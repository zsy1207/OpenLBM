"""Repair an official manylinux wheel and retain exact GNU OpenMP provenance.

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
import subprocess
import tempfile
import zipfile
from pathlib import Path

from verify_windows_wheel_runtime import require, sha, verify_record

NATIVE = "openlbm/libopenlbm.so"
IMAGE_X86_64 = (
    "quay.io/pypa/manylinux_2_28_x86_64@sha256:"
    "7d89e036b9493f94a0bb252c1db4ab3f71f5b83874cb274f85b3c40be712f513"
)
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
    return {
        "needed": sorted(needed),
        "rpath": rpath,
        "glibc_max": list(max(versions, default=(0, 0))),
    }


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


def verify_final(wheel: Path):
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
            wheel.name.endswith(f"-py3-none-manylinux_2_28_{architecture}.whl"),
            "unexpected final manylinux wheel tag",
        )
        origin = proof["original_libgomp"]
        require(
            re.fullmatch(r"[0-9a-f]{64}", origin["sha256"])
            and origin["rpm"]["source_rpm"].endswith(".src.rpm"),
            "unverified original libgomp source RPM",
        )
        if architecture == "x86_64":
            require(proof["image_ref"] == IMAGE_X86_64, "unexpected manylinux image provenance")
            require(
                origin["rpm"]["source_rpm"] == SOURCE_X86_64["filename"]
                and proof.get("corresponding_source") == SOURCE_X86_64,
                "unexpected exact libgomp corresponding source identity",
            )
    runtime, elf = inspected_archive(wheel, architecture)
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


def repair(wheel: Path, dest: Path):
    architecture = platform.machine()
    require(
        architecture in ("x86_64", "aarch64"), "unsupported Linux architecture for verified repair"
    )
    origin = original_runtime(wheel)
    if architecture == "x86_64":
        require(
            origin["rpm"]["source_rpm"] == SOURCE_X86_64["filename"],
            "different GNU runtime source requires review",
        )
    run("auditwheel", "show", str(wheel))
    version = run("auditwheel", "--version").strip()
    with tempfile.TemporaryDirectory(prefix="openlbm-auditwheel-") as temp:
        run("auditwheel", "repair", "-w", temp, str(wheel))
        outputs = list(Path(temp).glob("openlbm-*.whl"))
        require(len(outputs) == 1, "expected one repaired manylinux wheel")
        repaired = outputs[0]
        require(
            repaired.name.endswith(f"-py3-none-manylinux_2_28_{architecture}.whl"),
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
        if architecture == "x86_64":
            proof["corresponding_source"] = SOURCE_X86_64
        dest.mkdir(parents=True, exist_ok=True)
        final = dest / repaired.name
        rewrite_with_proof(repaired, final, proof)
        run("auditwheel", "show", str(final))
        verify_final(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--dest-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_final(args.wheel.resolve())
    else:
        require(args.dest_dir is not None, "repair requires destination")
        repair(args.wheel.resolve(), args.dest_dir.resolve())


if __name__ == "__main__":
    main()
