"""Fail-closed verification of an exact repaired Windows wheel and its actual CRT/OpenMP IAT.

Archive-only verification uses the build proof. Installed verification runs in
an independent venv with no compiler or library path override. For each bound
runtime import the actual loaded owner must match the exact authorized build
redist bytes, even if CPython loaded an app-local copy. A different runtime is
not presumed compatible; support for any such case requires a separate review.
"""

from __future__ import annotations

import argparse
import base64
import csv
import ctypes
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

NATIVE = "openlbm/openlbm.dll"
RUNTIMES = frozenset({"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll"})
RUNTIME_MEMBERS = {name: f"openlbm.libs/{name}" for name in RUNTIMES}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_record(z):
    names = z.namelist()
    require(len(names) == len(set(names)), "duplicate wheel archive entries")
    require(z.testzip() is None, "invalid wheel archive CRC")
    records = [name for name in names if name.endswith(".dist-info/RECORD")]
    require(len(records) == 1, "missing/ambiguous RECORD")
    rows = list(csv.reader(io.StringIO(z.read(records[0]).decode("utf-8"))))
    require(all(len(row) == 3 for row in rows), "malformed RECORD row")
    require(len(rows) == len({row[0] for row in rows}), "duplicate RECORD member")
    require(
        {row[0] for row in rows} == {name for name in names if not name.endswith("/")},
        "RECORD inventory mismatch",
    )
    for name, digest, size in rows:
        if name == records[0]:
            require(not digest and not size, "RECORD self digest must be empty")
        else:
            data = z.read(name)
            expected = "sha256=" + base64.urlsafe_b64encode(
                hashlib.sha256(data).digest()
            ).decode().rstrip("=")
            require(size == str(len(data)) and digest == expected, f"bad RECORD hash: {name}")


def parse_pe_evidence(data: bytes, *, native: bool):
    # Independent reparse of each exact wheel member. Never trust proof-supplied
    # IAT offsets or image sizes as the authority for reading process memory.
    import pefile

    try:
        image = pefile.PE(data=data)
    except pefile.PEFormatError as exc:
        raise RuntimeError("invalid PE member in Windows wheel") from exc
    require(image.FILE_HEADER.Machine == 0x8664, "expected AMD64 PE member")
    header = image.OPTIONAL_HEADER
    size = int(header.SizeOfImage)
    require(header.Magic == 0x20B, "expected PE32+ binary")
    slots = set()
    groups = {}
    for descriptor in getattr(image, "DIRECTORY_ENTRY_IMPORT", []):
        name = descriptor.dll.decode("ascii").lower()
        if name not in RUNTIMES:
            continue
        require(name not in groups, f"duplicate actual PE import group: {name}")
        rvas = [int(entry.address - header.ImageBase) for entry in descriptor.imports]
        require(
            rvas and all(0 <= rva <= size - 8 and rva % 8 == 0 for rva in rvas),
            f"invalid actual PE IAT slot: {name}",
        )
        require(
            len(rvas) == len(set(rvas)) and not slots.intersection(rvas),
            "duplicate actual PE IAT slot",
        )
        slots.update(rvas)
        groups[name] = rvas
    require(
        not any(
            d.dll.decode("ascii").lower() in RUNTIMES
            for d in getattr(image, "DIRECTORY_ENTRY_DELAY_IMPORT", [])
        ),
        "review actual delayed CRT/OpenMP imports",
    )
    metadata = {"size_of_image": size, "imports": groups}
    if native:
        identity = [header.MajorLinkerVersion, header.MinorLinkerVersion]
    else:
        require(bool(getattr(image, "VS_FIXEDFILEINFO", None)), "missing actual DLL FileVersion")
        version = image.VS_FIXEDFILEINFO[0]
        identity = [
            version.FileVersionMS >> 16,
            version.FileVersionMS & 65535,
            version.FileVersionLS >> 16,
            version.FileVersionLS & 65535,
        ]
    return metadata, identity


def validate_archive(wheel: Path, proof_path: Path):
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    require(
        proof.get("schema_version") == 1 and proof.get("raw_linker") == [14, 44],
        "invalid stable MSVC repair proof",
    )
    require(re.fullmatch(r"14\.44\.\d+", str(proof.get("toolset"))), "unknown stable MSVC toolset")
    require(wheel.name.endswith("-py3-none-win_amd64.whl"), "unexpected Windows wheel tag")
    require(
        proof.get("repaired_sha256") == sha(wheel.read_bytes()), "repaired wheel SHA-256 mismatch"
    )
    require(
        proof.get("vendored_redist_bytes") == "exact unmodified",
        "unverified redistributable provenance",
    )
    redist = proof.get("redist", {})
    require(set(redist) == RUNTIMES, "invalid runtime proof inventory")
    versions = []
    for name, spec in redist.items():
        version = spec.get("version")
        require(
            isinstance(version, list)
            and len(version) == 4
            and all(type(x) is int and x >= 0 for x in version)
            and version[:2] == [14, 44],
            f"invalid {name} FileVersion",
        )
        require(re.fullmatch(r"[0-9a-f]{64}", str(spec.get("sha256"))), f"invalid {name} SHA-256")
        versions.append(tuple(version))
    require(len(set(versions)) == 1, "mixed redist DLL versions")
    iat = proof.get("iat", {})
    expected_dlls = {NATIVE, *RUNTIME_MEMBERS.values()}
    require(set(iat) == expected_dlls, "invalid IAT image inventory")
    for member, metadata in iat.items():
        size = metadata.get("size_of_image")
        require(type(size) is int and 0 < size <= 2**32, f"invalid PE image size: {member}")
        groups = metadata.get("imports", {})
        require(set(groups) <= RUNTIMES, f"invalid IAT import group: {member}")
        slots = set()
        for name, rvas in groups.items():
            require(
                isinstance(rvas, list)
                and rvas
                and all(type(rva) is int and 0 <= rva <= size - 8 and rva % 8 == 0 for rva in rvas),
                f"invalid IAT slot: {member} -> {name}",
            )
            require(
                len(rvas) == len(set(rvas)) and not slots.intersection(rvas),
                f"duplicate IAT slot: {member}",
            )
            slots.update(rvas)
    require(set(iat[NATIVE]["imports"]) == RUNTIMES, "native runtime IAT proof is incomplete")
    with zipfile.ZipFile(wheel) as z:
        verify_record(z)
        notices = [
            n for n in z.namelist() if ".dist-info/licenses/" in n and Path(n).name == "NOTICE"
        ]
        require(
            len(notices) == 1 and sha(z.read(notices[0])) == proof.get("notice_sha256"),
            "missing or changed Microsoft runtime NOTICE",
        )
        require(
            {name for name in z.namelist() if name.lower().endswith(".dll")} == expected_dlls,
            "unexpected exact Windows runtime DLL inventory",
        )
        native_data = z.read(NATIVE)
        require(proof.get("native_sha256") == sha(native_data), "native member SHA-256 mismatch")
        actual_iat, linker = parse_pe_evidence(native_data, native=True)
        require(
            actual_iat == iat[NATIVE] and linker == proof["raw_linker"],
            "actual native PE IAT/linker does not match proof",
        )
        for name, member in RUNTIME_MEMBERS.items():
            data = z.read(member)
            require(
                redist[name]["sha256"] == sha(data), f"official redist SHA-256 mismatch: {name}"
            )
            actual_iat, version = parse_pe_evidence(data, native=False)
            require(
                actual_iat == iat[member] and version == redist[name]["version"],
                f"actual runtime PE IAT/version does not match proof: {name}",
            )
        require(
            "# start delvewheel patch" in z.read("openlbm/__init__.py").decode("utf-8"),
            "missing delvewheel DLL loader patch",
        )
    return proof


def verify_installed(proof):
    require(
        sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8,
        "requires Windows AMD64 interpreter",
    )
    import eccodes
    import netCDF4
    import numpy as np
    import openlbm
    import xarray

    prefix = Path(sys.prefix).resolve()
    package = Path(openlbm.__file__).resolve().parent
    require(package.is_relative_to(prefix), "OpenLBM imported outside the isolated test prefix")
    native = (package / "openlbm.dll").resolve()
    expected_runtime = {
        name: (package.parent / member).resolve() for name, member in RUNTIME_MEMBERS.items()
    }
    require(
        all(path.is_relative_to(prefix) for path in expected_runtime.values()),
        "runtime install escapes isolated prefix",
    )
    for name, path in expected_runtime.items():
        require(
            path.is_file() and sha(path.read_bytes()) == proof["redist"][name]["sha256"],
            f"installed wheel runtime bytes differ: {name}",
        )
    require(
        openlbm.find_library().resolve() == native, "native library lookup escaped the exact wheel"
    )
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleExW.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    kernel.GetModuleHandleExW.restype = ctypes.c_int
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    kernel.GetModuleFileNameW.restype = ctypes.c_uint32

    def module_path(handle):
        buf = ctypes.create_unicode_buffer(32768)
        n = kernel.GetModuleFileNameW(handle, buf, len(buf))
        require(0 < n < len(buf), f"GetModuleFileNameW failed: {ctypes.get_last_error()}")
        return Path(buf.value).resolve()

    def bound_owner(address):
        require(address is not None and address > 0, "unbound IAT import")
        owner = ctypes.c_void_p()
        require(
            kernel.GetModuleHandleExW(6, ctypes.c_void_p(address), ctypes.byref(owner)),
            f"cannot resolve IAT owner: {ctypes.get_last_error()}",
        )
        return owner.value, module_path(owner.value)

    with openlbm.DryLBM(truncation=3, nlev=2, num_threads=2) as model:
        require(
            Path(model._core.path).resolve() == native
            and module_path(model._core.lib._handle) == native,
            "actual native module path mismatch",
        )
        require(
            sha(native.read_bytes()) == proof["native_sha256"],
            "actual native module SHA-256 mismatch",
        )
        q = np.zeros((model.nlev, model.nlat, model.nlon))
        q[0] = 1e-6 * np.cos(np.radians(model.lat[:, None]))
        result = model.solve_steady(forcing_T=q, tol=1e-8, max_iter=100)
        require(
            result["info"].converged and np.linalg.norm(result["T"]) > 0,
            "nonzero native solve failed",
        )
        print(
            "Default dependencies loaded:",
            np.__version__,
            netCDF4.__version__,
            xarray.__version__,
            eccodes.codes_get_api_version(),
        )
        actual = {}
        pending = [(NATIVE, model._core.lib._handle)]
        processed = set()
        while pending:
            member, handle = pending.pop()
            if member in processed:
                continue
            processed.add(member)
            for imported, rvas in proof["iat"][member]["imports"].items():
                for rva in rvas:
                    address = ctypes.c_void_p.from_address(handle + rva).value
                    owner, path = bound_owner(address)
                    name = path.name.lower()
                    require(
                        name in RUNTIMES,
                        f"unexpected bound runtime owner: {member} -> {imported}: {path}",
                    )
                    if name in actual:
                        require(
                            actual[name] == (owner, path),
                            f"multiple runtime modules loaded for {name}",
                        )
                        continue
                    digest = sha(path.read_bytes())
                    require(
                        digest == proof["redist"][name]["sha256"],
                        f"bound runtime differs from exact official toolset bytes: {path}",
                    )
                    actual[name] = (owner, path)
                    pending.append((RUNTIME_MEMBERS[name], owner))
        require(
            set(actual) == RUNTIMES and processed == {NATIVE, *RUNTIME_MEMBERS.values()},
            "incomplete actual direct/transitive runtime audit",
        )
        require(
            actual["vcomp140.dll"][1] == expected_runtime["vcomp140.dll"],
            "OpenMP runtime was not loaded from the exact wheel",
        )
        for name, (_, path) in sorted(actual.items()):
            print(
                "Verified actual IAT owner:",
                name,
                path,
                proof["redist"][name]["version"],
                proof["redist"][name]["sha256"],
                "wheel-owned" if path == expected_runtime[name] else "external byte-identical",
            )
    print("Windows exact official runtime IAT verified on", sys.version)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--archive-only", action="store_true")
    args = p.parse_args()
    proof = validate_archive(args.wheel, args.proof)
    print("Exact repaired wheel archive and redist proof verified:", args.wheel.name)
    if not args.archive_only:
        verify_installed(proof)


if __name__ == "__main__":
    main()
