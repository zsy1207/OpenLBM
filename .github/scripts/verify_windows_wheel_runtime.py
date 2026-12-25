"""Fail-closed verification of an exact repaired Windows wheel and its actual CRT/OpenMP IAT.

Archive-only verification uses the build proof. Installed verification runs in
an independent venv with no compiler or library path override. For each bound
runtime import the actual loaded owner must match the exact wheel bytes or be
an independently verified, Microsoft-signed compatible runtime loaded from the
actual System32 or CPython app-local directory. Different, older, unsigned or
untrusted runtime files are not presumed compatible.
"""

from __future__ import annotations

import argparse
import base64
import csv
import ctypes
import hashlib
import importlib
import io
import json
import os
import re
import subprocess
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


def runtime_family(name: str) -> bool:
    return (
        re.fullmatch(r"(?:msvcp|vcruntime|vcomp|concrt)14[0-9][a-z0-9_]*\.dll", name.lower())
        is not None
    )


def parse_pe_evidence(data: bytes, *, native: bool, expected_name: str | None = None):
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
            require(not runtime_family(name), f"unreviewed Microsoft runtime import: {name}")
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
            runtime_family(d.dll.decode("ascii").lower())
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
        if expected_name is not None:
            originals = set()
            for entries in getattr(image, "FileInfo", []):
                for entry in entries if isinstance(entries, list) else [entries]:
                    for table in getattr(entry, "StringTable", []):
                        for key, value in table.entries.items():
                            if key.decode("ascii").casefold() == "originalfilename":
                                originals.add(value.decode("ascii").strip("\x00").casefold())
            require(
                originals == {expected_name.casefold()},
                f"unexpected actual original filename for {expected_name}: {originals}",
            )
    return metadata, identity


def parse_import_targets(data: bytes):
    # Re-read actual PE import names/ordinals as well as the complete RVA table.
    # The exact bound export address, not merely an address in the right DLL,
    # must match every audited slot.
    import pefile

    image = pefile.PE(data=data)
    targets = {}
    for descriptor in getattr(image, "DIRECTORY_ENTRY_IMPORT", []):
        name = descriptor.dll.decode("ascii").lower()
        if name not in RUNTIMES:
            continue
        require(name not in targets, f"duplicate actual runtime target group: {name}")
        group = {}
        for entry in descriptor.imports:
            rva = int(entry.address - image.OPTIONAL_HEADER.ImageBase)
            target = entry.name if entry.name is not None else entry.ordinal
            require(
                (isinstance(target, bytes) and bool(target) and b"\x00" not in target)
                or (type(target) is int and 0 < target <= 65535),
                f"invalid actual PE import symbol: {name}",
            )
            require(rva not in group, "duplicate actual PE import target")
            group[rva] = target
        targets[name] = group
    return targets


def validate_archive(wheel: Path, proof_path: Path):
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    require(
        proof.get("schema_version") == 1 and proof.get("raw_linker") == [14, 44],
        "invalid stable MSVC repair proof",
    )
    require(re.fullmatch(r"14\.44\.\d+", str(proof.get("toolset"))), "unknown stable MSVC toolset")
    toolset_floor = (*map(int, proof["toolset"].split(".")), 0)
    compilers = proof.get("compilers", {})
    require(set(compilers) == {"cl.exe", "link.exe"}, "missing actual compiler/linker provenance")
    for name, family in (("cl.exe", [19, 44]), ("link.exe", [14, 44])):
        file_version = compilers[name].get("file_version", [])
        require(
            len(file_version) == 4
            and file_version[:2] == family
            and all(type(x) is int and x >= 0 for x in file_version),
            f"unexpected actual {name} version proof",
        )
        require(
            re.fullmatch(r"[0-9a-f]{64}", str(compilers[name].get("sha256"))),
            f"missing actual {name} hash",
        )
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
        require(
            tuple(version) >= toolset_floor,
            f"{name} FileVersion older than selected toolset release",
        )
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
            actual_iat, version = parse_pe_evidence(data, native=False, expected_name=name)
            require(
                actual_iat == iat[member] and version == redist[name]["version"],
                f"actual runtime PE IAT/version does not match proof: {name}",
            )
        require(
            "# start delvewheel patch" in z.read("openlbm/__init__.py").decode("utf-8"),
            "missing delvewheel DLL loader patch",
        )
    return proof


def trusted_external_location(path: Path, system_directory: Path, python_directory: Path) -> bool:
    # Do not accept arbitrary app-local/package/PATH directories, descendants,
    # reparse points escaping the trusted locations, or a basename alone.
    resolved = path.resolve()
    return resolved.parent in {system_directory.resolve(), python_directory.resolve()}


def validate_external_evidence(
    name, path, version, minimum, signature, system_directory, python_directory
):
    require(
        name in RUNTIMES - {"vcomp140.dll"} and path.name.casefold() == name.casefold(),
        f"external {name} is not allowed",
    )
    require(
        trusted_external_location(path, system_directory, python_directory),
        f"external CRT in untrusted location: {path}",
    )
    require(
        len(version) == 4
        and all(type(x) is int and x >= 0 for x in version)
        and version[0] == 14
        and tuple(version) >= tuple(minimum),
        f"external CRT older than selected toolset runtime: {path}: {version} < {minimum}",
    )
    subject = signature.get("subject") or ""
    require(
        signature.get("status") == "Valid"
        and re.search(r"(?:^|,\s*)O=Microsoft Corporation(?:,|$)", subject, re.IGNORECASE),
        f"untrusted Microsoft Authenticode signature: {path}: {signature.get('status')} {subject}",
    )
    require(
        re.fullmatch(r"[0-9a-fA-F]{40}", str(signature.get("thumbprint"))),
        f"missing trusted signer fingerprint: {path}",
    )


def check_bound_version(importer, importer_version, imported, owner_version, minimum):
    # Every actual CRT must be at least the selected runtime for this OpenLBM
    # build. Microsoft documents v14 binary compatibility, not an unrestricted
    # guarantee for arbitrary DLL mixtures. Log a mixed-family binding only as
    # this configuration's empirical evidence; the full runtime/I/O matrix is
    # separately mandatory. Never downgrade the floor to match a process.
    require(
        owner_version[0] == 14 and tuple(owner_version) >= tuple(minimum),
        f"bound CRT older than selected OpenLBM runtime: {imported} {owner_version} < {minimum}",
    )
    if tuple(owner_version[:2]) < tuple(importer_version[:2]):
        print(
            "Observed mixed-version CRT binding (empirical test only):",
            importer,
            importer_version,
            "->",
            imported,
            owner_version,
            flush=True,
        )


def microsoft_authenticode(path: Path, system_directory: Path):
    # Use the actual Windows SystemDirectory returned by the OS, not PATH or a
    # user-controlled SystemRoot. PowerShell Authenticode handles catalog signatures.
    powershell = (system_directory / "WindowsPowerShell/v1.0/powershell.exe").resolve()
    require(
        powershell.is_file() and powershell.is_relative_to(system_directory),
        "trusted Windows PowerShell not found",
    )
    command = (
        "$s=Get-AuthenticodeSignature -LiteralPath $env:OPENLBM_AUTHENTICODE_PATH; "
        "[pscustomobject]@{status=$s.Status.ToString(); "
        "subject=$s.SignerCertificate.Subject; thumbprint=$s.SignerCertificate.Thumbprint; "
        "issuer=$s.SignerCertificate.Issuer; signature_type=[string]$s.SignatureType} "
        "| ConvertTo-Json -Compress"
    )
    env = {**os.environ, "OPENLBM_AUTHENTICODE_PATH": str(path)}
    proc = subprocess.run(
        [str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=45,
    )
    return json.loads(proc.stdout)


def verify_installed(proof, *, openlbm_first=False):
    require(
        sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8,
        "requires Windows AMD64 interpreter",
    )
    # Separate processes exercise both common import orders; this is never a
    # technique to force an older DLL over an already loaded runtime.
    early_model = None
    if openlbm_first:
        first = importlib.import_module("openlbm")
        # Keep the native handle alive across the other default dependencies'
        # imports; this tests actual native-first, not just __init__ order.
        early_model = first.DryLBM(truncation=3, nlev=2, num_threads=2)
    import eccodes
    import netCDF4
    import numpy as np
    import xarray

    openlbm = importlib.import_module("openlbm")  # default dependencies-first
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
    kernel.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel.GetProcAddress.restype = ctypes.c_void_p
    kernel.GetSystemDirectoryW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
    kernel.GetSystemDirectoryW.restype = ctypes.c_uint32
    system_buffer = ctypes.create_unicode_buffer(32768)
    n = kernel.GetSystemDirectoryW(system_buffer, len(system_buffer))
    require(0 < n < len(system_buffer), "GetSystemDirectoryW failed")
    system_directory = Path(system_buffer.value).resolve()
    python_directory = Path(sys.base_prefix).resolve()
    require(
        Path(sys._base_executable).resolve().parent == python_directory,
        "cannot establish actual CPython app-local directory",
    )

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

    def export_address(owner, symbol):
        arg = (
            ctypes.cast(ctypes.c_char_p(symbol), ctypes.c_void_p)
            if isinstance(symbol, bytes)
            else ctypes.c_void_p(symbol)
        )
        return kernel.GetProcAddress(owner, arg)

    def actual_runtime_data(name, owner, path):
        data = path.read_bytes()
        digest = sha(data)
        metadata, version = parse_pe_evidence(data, native=False, expected_name=name)
        minimum = proof["redist"][name]["version"]
        wheel_owned = path == expected_runtime[name]
        evidence = {
            "name": name,
            "path": str(path),
            "version": version,
            "sha256": digest,
            "wheel_owned": wheel_owned,
        }
        print("Actual bound runtime evidence:", json.dumps(evidence), flush=True)
        if wheel_owned:
            require(
                digest == proof["redist"][name]["sha256"]
                and version == minimum
                and metadata == proof["iat"][RUNTIME_MEMBERS[name]],
                f"wheel-owned runtime does not match exact official proof: {path}",
            )
        else:
            require(
                name != "vcomp140.dll"
                and trusted_external_location(path, system_directory, python_directory),
                f"untrusted external runtime path: {path}",
            )
            signature = microsoft_authenticode(path, system_directory)
            evidence["signature"] = signature
            print("External CRT Microsoft signature evidence:", json.dumps(evidence), flush=True)
            validate_external_evidence(
                name, path, version, minimum, signature, system_directory, python_directory
            )
            require(
                sha(path.read_bytes()) == digest,
                f"external runtime bytes changed during verification: {path}",
            )
        return {
            "handle": owner,
            "path": path,
            "sha256": digest,
            "version": version,
            "iat": metadata,
            "targets": parse_import_targets(data),
        }

    with (
        early_model
        if early_model is not None
        else openlbm.DryLBM(truncation=3, nlev=2, num_threads=2)
    ) as model:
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
            result["info"].converged
            and result["info"].rel_residual < 1e-8
            and np.linalg.norm(result["T"]) > 0
            and np.isfinite(result["T"]).all(),
            "nonzero native solve failed",
        )
        print(
            "Import order:",
            "OpenLBM-first" if openlbm_first else "default dependencies-first",
            "versions:",
            np.__version__,
            netCDF4.__version__,
            xarray.__version__,
            eccodes.codes_get_api_version(),
            flush=True,
        )
        actual = {}
        pending = [
            (
                NATIVE,
                model._core.lib._handle,
                proof["raw_linker"],
                proof["iat"][NATIVE],
                parse_import_targets(native.read_bytes()),
            )
        ]
        processed = set()
        while pending:
            member, handle, importer_version, metadata, targets = pending.pop()
            if member in processed:
                continue
            processed.add(member)
            require(
                set(targets) == set(metadata["imports"]),
                f"incomplete actual PE symbol groups: {member}",
            )
            for imported, rvas in metadata["imports"].items():
                require(
                    set(targets[imported]) == set(rvas),
                    f"incomplete actual PE import symbol slots: {member} -> {imported}",
                )
                for rva in rvas:
                    address = ctypes.c_void_p.from_address(handle + rva).value
                    owner, path = bound_owner(address)
                    name = path.name.lower()
                    require(
                        name == imported and name in RUNTIMES,
                        f"unreviewed bound runtime owner/forwarder: {member} -> {imported}: {path}",
                    )
                    symbol = targets[imported][rva]
                    require(
                        export_address(owner, symbol) == address,
                        f"incorrect actual runtime import binding: {member} "
                        f"-> {imported} {symbol!r}",
                    )
                    if name in actual:
                        require(
                            actual[name]["handle"] == owner and actual[name]["path"] == path,
                            f"multiple runtime modules loaded for {name}",
                        )
                    else:
                        evidence = actual_runtime_data(name, owner, path)
                        actual[name] = evidence
                        pending.append(
                            (
                                RUNTIME_MEMBERS[name],
                                owner,
                                evidence["version"],
                                evidence["iat"],
                                evidence["targets"],
                            )
                        )
                    check_bound_version(
                        member,
                        importer_version,
                        imported,
                        actual[name]["version"],
                        proof["redist"][name]["version"],
                    )
        require(
            set(actual) == RUNTIMES and processed == {NATIVE, *RUNTIME_MEMBERS.values()},
            "incomplete actual direct/transitive runtime audit",
        )
        require(
            actual["vcomp140.dll"]["path"] == expected_runtime["vcomp140.dll"],
            "OpenMP runtime was not loaded from the exact wheel",
        )
        for name, evidence in sorted(actual.items()):
            require(
                sha(evidence["path"].read_bytes()) == evidence["sha256"],
                f"actual runtime bytes changed during IAT audit: {name}",
            )
        crt_versions = {
            name: record["version"] for name, record in actual.items() if name != "vcomp140.dll"
        }
        if len({tuple(version) for version in crt_versions.values()}) > 1:
            print(
                "Mixed CRT versions in this empirically tested process "
                "(not a general vendor guarantee):",
                crt_versions,
                flush=True,
            )
    print(
        "Windows exact or authenticated compatible runtime IAT and actual symbols verified on",
        sys.version,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--archive-only", action="store_true")
    p.add_argument("--openlbm-first", action="store_true")
    args = p.parse_args()
    proof = validate_archive(args.wheel, args.proof)
    print("Exact repaired wheel archive and redist proof verified:", args.wheel.name)
    if not args.archive_only:
        verify_installed(proof, openlbm_first=args.openlbm_first)


if __name__ == "__main__":
    main()
