"""CIBW win_amd64 repair: exact installed MSVC redist, unchanged DLL bytes.

Invoke from the same initialized x64 developer environment as the native build.
The PE import/version checks are technical provenance controls, not a licensing
opinion or a full Windows runtime compatibility test. Release requires the
separate installed IAT smoke for every advertised CPython version.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pefile

CRT = {"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"}
OMP = {"vcomp140.dll"}
ALLOWED = CRT | OMP
NATIVE = "openlbm/openlbm.dll"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pe(data):
    p = pefile.PE(data=data)
    require(p.FILE_HEADER.Machine == 0x8664, "expected AMD64 PE")
    return p


def pair(p):
    return p.OPTIONAL_HEADER.MajorLinkerVersion, p.OPTIONAL_HEADER.MinorLinkerVersion


def version(p):
    require(bool(getattr(p, "VS_FIXEDFILEINFO", None)), "missing actual DLL file version")
    v = p.VS_FIXEDFILEINFO[0]
    return (
        v.FileVersionMS >> 16,
        v.FileVersionMS & 65535,
        v.FileVersionLS >> 16,
        v.FileVersionLS & 65535,
    )


def path_env(name):
    value = os.environ.get(name, "")
    p = Path(value)
    require(p.is_absolute() and p.is_dir(), f"missing initialized VS {name}")
    return p.resolve()


def imports(p):
    return {d.dll.decode("ascii").lower() for d in p.DIRECTORY_ENTRY_IMPORT}


def discover_redist(linker):
    tools = path_env("VCToolsInstallDir")
    vc = path_env("VCINSTALLDIR")
    tc = os.environ.get("VCToolsVersion", "")
    require(re.fullmatch(r"14\.\d+\.\d+", tc) is not None, "unknown actual MSVC toolset")
    require(
        os.environ.get("VSCMD_ARG_TGT_ARCH", "").lower() == "x64",
        "initialize x64 VS developer environment",
    )
    require(
        tools == (vc / "Tools/MSVC" / tc).resolve(),
        "VCToolsInstallDir does not belong to actual VS",
    )
    require(
        tuple(map(int, tc.split(".")[:2])) == linker, "raw PE linker differs from selected toolset"
    )
    # Compare complete numeric selected toolset release (VC Tools directory)
    # to actual paired REDIST FileVersions, not the incidental patch of one cl.exe.
    # Official paired CRT files can legitimately have a different internal patch.
    toolset_floor = (*map(int, tc.split(".")), 0)
    compilers = {}
    for name in ("cl.exe", "link.exe"):
        exe = shutil.which(name)
        require(
            exe and Path(exe).resolve().is_relative_to(tools),
            f"actual {name} not from selected toolset",
        )
        actual = Path(exe).resolve()
        binary = actual.read_bytes()
        file_version = version(pe(binary))
        expected_family = (19, 44) if name == "cl.exe" else (14, 44)
        require(
            file_version[:2] == expected_family,
            f"unexpected actual {name} FileVersion {file_version}",
        )
        compilers[name] = {"path": str(actual), "file_version": file_version, "sha256": sha(binary)}
    # vcvars can set VCToolsRedistDir to a NEWER, different toolset than the
    # chosen compiler. Do not trust that variable without comparison. Use
    # the uniquely matching installed official x64 release directory.
    redist_parent = (vc / "Redist/MSVC").resolve()
    candidates = [
        p.resolve()
        for p in redist_parent.iterdir()
        if p.is_dir() and re.fullmatch(rf"{linker[0]}\.{linker[1]}\.\d+", p.name)
    ]
    require(
        len(candidates) == 1,
        "expected exactly one same-toolset installed official redist directory",
    )
    redist = candidates[0]
    require(redist.is_relative_to(redist_parent), "redist symlink escapes official install")
    # Same toolset family, patch build numbers can differ (as in official
    # installed 14.44 compiler+redist). Do not select a generic v14x alias.
    x64 = redist / "x64"
    families = [
        p for p in x64.iterdir() if p.is_dir() and re.fullmatch(r"Microsoft\.VC\d+\.CRT", p.name)
    ]
    require(len(families) == 1, "missing/ambiguous x64 release CRT family")
    crt = families[0].resolve()
    omp = (x64 / (crt.name.removesuffix(".CRT") + ".OpenMP")).resolve()
    require(
        crt.is_relative_to(redist) and omp.is_relative_to(redist) and omp.is_dir(),
        "not a matching official release CRT/OpenMP directory",
    )
    sources = {n: ((crt if n in CRT else omp) / n).resolve() for n in ALLOWED}
    info = {}
    for name, src in sources.items():
        require(src.is_file() and src.is_relative_to(redist), f"missing exact official {name}")
        b = src.read_bytes()
        v = version(pe(b))
        require(v[:2] == linker, f"{name} version {v} does not match toolset {linker}")
        require(
            v >= toolset_floor,
            f"{name} actual FileVersion {v} is older than selected toolset release {toolset_floor}",
        )
        info[name] = {"path": str(src), "sha256": sha(b), "version": v}
    require(len({d["version"] for d in info.values()}) == 1, "mixed redist DLL releases")
    print("Selected toolset/redist (not generic PATH):", tc, redist)
    print("Developer VCToolsRedistDir recorded as:", os.environ.get("VCToolsRedistDir"))
    return crt, omp, sources, info, compilers


def inspect_record(z):
    names = z.namelist()
    require(len(names) == len(set(names)), "duplicate wheel archive entries")
    recs = [n for n in names if n.endswith(".dist-info/RECORD")]
    require(len(recs) == 1, "missing/ambiguous RECORD")
    rows = list(csv.reader(io.StringIO(z.read(recs[0]).decode("utf-8"))))
    require(
        len(rows) == len({r[0] for r in rows})
        and {r[0] for r in rows} == {n for n in names if not n.endswith("/")},
        "RECORD inventory mismatch",
    )
    for name, digest, size in rows:
        if name == recs[0]:
            require(not digest and not size, "RECORD self digest must be empty")
        else:
            data = z.read(name)
            expect = "sha256=" + base64.urlsafe_b64encode(
                hashlib.sha256(data).digest()
            ).decode().rstrip("=")
            require(int(size) == len(data) and digest == expect, f"bad RECORD hash: {name}")


def iat_metadata(data):
    p = pe(data)
    size = int(p.OPTIONAL_HEADER.SizeOfImage)
    groups = {}
    slots = set()
    for desc in p.DIRECTORY_ENTRY_IMPORT:
        name = desc.dll.decode("ascii").lower()
        if name not in ALLOWED:
            continue
        require(name not in groups, f"duplicate PE import descriptor for {name}")
        rvas = [int(i.address - p.OPTIONAL_HEADER.ImageBase) for i in desc.imports]
        require(
            rvas and all(0 <= rva <= size - 8 and rva % 8 == 0 for rva in rvas),
            "invalid IAT slot RVA",
        )
        require(len(rvas) == len(set(rvas)) and not slots.intersection(rvas), "duplicate IAT slot")
        slots.update(rvas)
        groups[name] = rvas
    require(
        not any(
            d.dll.decode("ascii").lower() in ALLOWED
            for d in getattr(p, "DIRECTORY_ENTRY_DELAY_IMPORT", [])
        ),
        "review delayed CRT/OpenMP imports",
    )
    return {"size_of_image": size, "imports": groups}


def repair(wheel, dest):
    require(sys.platform == "win32", "Windows-only repair")
    wheel, dest = wheel.resolve(), dest.resolve()
    require(wheel.name.endswith("-py3-none-win_amd64.whl"), "unexpected wheel tag")
    require(not (dest / wheel.name).exists(), "refusing to overwrite repaired wheel")
    with zipfile.ZipFile(wheel) as z:
        inspect_record(z)
        require(
            [n for n in z.namelist() if n.lower().endswith(".dll")] == [NATIVE],
            "unexpected raw wheel DLL inventory",
        )
        notices = [
            n for n in z.namelist() if ".dist-info/licenses/" in n and Path(n).name == "NOTICE"
        ]
        require(len(notices) == 1, "missing exact Microsoft runtime redistribution NOTICE")
        notice, notice_sha = notices[0], sha(z.read(notices[0]))
        native = z.read(NATIVE)
        p = pe(native)
        linker = pair(p)
        require(
            linker == (14, 44),
            "Windows wheels require the explicitly selected stable MSVC 14.44 toolset",
        )
        require(
            imports(p) & ALLOWED == ALLOWED,
            "review changed native MSVC runtime imports before repair",
        )
    crt, omp, sources, info, compilers = discover_redist(linker)
    env = dict(os.environ)
    root = Path(os.environ["SystemRoot"])
    env["PATH"] = os.pathsep.join(map(str, (Path(sys.executable).parent, root / "System32", root)))
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    tool = [sys.executable, "-W", "error::UserWarning:delvewheel._dll_utils", "-m", "delvewheel"]
    flags = ["--analyze-existing", "--add-path", os.pathsep.join(map(str, (crt, omp)))]
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="openlbm-redist-repair-") as cwd:
        show = subprocess.run(
            [*tool, "show", *flags, str(wheel)],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        ).stdout
        print(show, end="")
        found = {}
        for line in show.splitlines():
            m = re.fullmatch(r"\s+([^\s]+\.dll) \((.+)\)\s*", line, re.IGNORECASE)
            if m:
                key = m.group(1).lower()
                require(key not in found, f"duplicate repair source for {key}")
                found[key] = Path(m.group(2)).resolve()
        require(found == sources, "delvewheel resolved unexpected or non-official redist paths")
        subprocess.run(
            [*tool, "repair", *flags, "--no-mangle-all", "-w", str(dest), str(wheel)],
            cwd=cwd,
            env=env,
            check=True,
        )
    out = dest / wheel.name
    require(out.is_file(), "repaired wheel missing")
    with zipfile.ZipFile(out) as z:
        inspect_record(z)
        require(z.read(NATIVE) == native, "native DLL unexpectedly changed under no-mangle")
        require(
            notice in z.namelist() and sha(z.read(notice)) == notice_sha,
            "runtime NOTICE changed during repair",
        )
        vendored = {
            Path(n).name.lower(): n
            for n in z.namelist()
            if n.startswith("openlbm.libs/") and n.lower().endswith(".dll")
        }
        expected_dlls = {NATIVE, *(f"openlbm.libs/{name}" for name in ALLOWED)}
        require(
            {n for n in z.namelist() if n.lower().endswith(".dll")} == expected_dlls,
            "unexpected repaired DLL inventory",
        )
        require(set(vendored) == ALLOWED, "unexpected bundled DLL inventory")
        for name, member in vendored.items():
            require(
                sha(z.read(member)) == info[name]["sha256"],
                f"Microsoft redistributable bytes modified: {name}",
            )
        require(
            "# start delvewheel patch" in z.read("openlbm/__init__.py").decode("utf-8"),
            "missing DLL loader patch",
        )
        iat = {NATIVE: iat_metadata(native)}
        iat.update({member: iat_metadata(z.read(member)) for member in vendored.values()})
    require(set(iat[NATIVE]["imports"]) == ALLOWED, "unaccounted native CRT/OpenMP import groups")
    result = {
        "schema_version": 1,
        "toolset": os.environ["VCToolsVersion"],
        "raw_linker": linker,
        "compilers": compilers,
        "raw_sha256": sha(wheel.read_bytes()),
        "repaired_sha256": sha(out.read_bytes()),
        "native_sha256": sha(native),
        "notice_sha256": notice_sha,
        "redist": info,
        "iat": iat,
        "vendored_redist_bytes": "exact unmodified",
    }
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--dest-dir", type=Path, required=True)
    p.add_argument("--proof", type=Path, default=os.environ.get("OPENLBM_WINDOWS_REPAIR_PROOF"))
    a = p.parse_args()
    require(a.proof is not None, "a Windows repair proof output is mandatory")
    require(not a.proof.exists(), "refusing to overwrite Windows repair proof")
    r = repair(a.wheel, a.dest_dir)
    with a.proof.open("x", encoding="utf-8") as f:
        json.dump(r, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
