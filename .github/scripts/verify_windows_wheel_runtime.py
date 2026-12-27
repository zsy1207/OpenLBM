"""Verify a Windows wheel's C-only DLL exports, static CRT, and exact OpenMP binding.

The MSVC Python wheel exports only the public opaque C ABI and has a private
static CRT. Other dependencies may load their own CRTs; no dynamic CRT may be
referenced by either of this wheel's two native DLLs. The original bundled
Microsoft OpenMP DLL is independently reparsed and each actual IAT slot verified.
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
import re
import sys
import zipfile
from pathlib import Path

NATIVE = "openlbm/openlbm.dll"
AVX2_SECTION_NAME = ".lbmavx2"
RUNTIMES = frozenset({"vcomp140.dll"})
RUNTIME_MODE = "static-crt-c-abi-only"
RUNTIME_MEMBERS = {name: f"openlbm.libs/{name}" for name in RUNTIMES}
_YMM_RE = re.compile(r"\bymm\d+\b")
_ZMM_RE = re.compile(r"\bzmm\d+\b")
_FMA_RE = re.compile(r"^vf(?:n)?m(?:add|sub)\d*(?:pd|ps|sd|ss)$")
_F16C_MNEMONICS = frozenset({"vcvtph2ps", "vcvtps2ph"})
_BMI1_MNEMONICS = frozenset({"andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt"})
_BMI2_MNEMONICS = frozenset({"bzhi", "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx"})
_NON_SIMD_V_MNEMONICS = frozenset({"verr", "verw"})
_VEX_EVEX_PREFIX_BYTES = frozenset({0xC4, 0xC5, 0x62})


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
    name = name.lower()
    return bool(
        re.fullmatch(
            r"(?:msvcrt|msvcr[0-9a-z_]+|msvcp[0-9a-z_]+|vcruntime[0-9a-z_]+|vcomp[0-9a-z_]+|concrt[0-9a-z_]+|ucrtbase[d]?)\.dll",
            name,
        )
        or re.fullmatch(r"(?:api|ext)-ms-win-crt-[a-z0-9_-]+\.dll", name)
    )


def expected_c_exports():
    header = Path(__file__).resolve().parents[2] / "cpp/include/openlbm/c_api.hpp"
    names = re.findall(
        r"\bOPENLBM_C_API\s+[^;()]+?\b(openlbm_[a-z0-9_]+)\s*\(", header.read_text(encoding="utf-8")
    )
    require(len(names) == 56 and len(set(names)) == 56, "review public C ABI inventory changes")
    return sorted(names)


def actual_c_exports(data):
    import pefile

    try:
        image = pefile.PE(data=data)
    except pefile.PEFormatError as exc:
        raise RuntimeError("invalid PE member in Windows wheel") from exc
    require(
        image.FILE_HEADER.Machine == 0x8664 and image.OPTIONAL_HEADER.Magic == 0x20B,
        "expected AMD64 PE32+ DLL exports",
    )
    directory = getattr(image, "DIRECTORY_ENTRY_EXPORT", None)
    require(directory is not None, "missing public C ABI exports")
    expected = expected_c_exports()
    require(
        directory.struct.NumberOfFunctions == directory.struct.NumberOfNames == len(expected),
        "C ABI export directory must contain exactly the reviewed named functions",
    )
    names, ordinals = [], set()
    for item in directory.symbols:
        require(
            item.name is not None and not item.forwarder, "ordinal-only or forwarded DLL export"
        )
        require(item.ordinal not in ordinals, "duplicate DLL export ordinal")
        ordinals.add(item.ordinal)
        section = image.get_section_by_rva(item.address)
        require(
            0 < item.address < image.OPTIONAL_HEADER.SizeOfImage
            and section is not None
            and section.Characteristics & 0x20000000,
            "C ABI export must point to executable DLL code",
        )
        names.append(item.name.decode("ascii"))
    require(
        sorted(names) == expected,
        "Windows wheel must export exactly the public C ABI (no C++ exports)",
    )
    return sorted(names)


def _decode_pe_section_name(raw_name: bytes) -> str:
    return raw_name.rstrip(b"\x00").decode("ascii", errors="replace")


def _classify_disallowed_x86_64_insn(
    mnemonic: str, op_str: str, first_byte: int
) -> tuple[bool, bool, tuple[str, ...]]:
    """Return (has_ymm, has_fma, disallowed_reasons) for one x86-64 instruction."""
    mnem = mnemonic.lower()
    ops = op_str.lower()
    reasons: list[str] = []

    has_ymm = bool(_YMM_RE.search(ops))
    has_zmm = bool(_ZMM_RE.search(ops))
    has_fma = bool(_FMA_RE.match(mnem))
    has_f16c = mnem in _F16C_MNEMONICS
    has_movbe = mnem == "movbe"
    has_bmi1 = mnem in _BMI1_MNEMONICS
    has_bmi2 = mnem in _BMI2_MNEMONICS
    has_lzcnt = mnem == "lzcnt"
    has_vex = first_byte in _VEX_EVEX_PREFIX_BYTES or (
        mnem.startswith("v") and mnem not in _NON_SIMD_V_MNEMONICS
    )

    if has_vex:
        reasons.append("VEX")
    if has_ymm or has_zmm:
        reasons.append("YMM" if has_ymm else "ZMM")
    if has_fma:
        reasons.append("FMA")
    if has_f16c:
        reasons.append("F16C")
    if has_movbe:
        reasons.append("MOVBE")
    if has_bmi1:
        reasons.append("BMI1")
    if has_bmi2:
        reasons.append("BMI2")
    if has_lzcnt:
        reasons.append("LZCNT")

    return has_ymm, has_fma, tuple(reasons)


def audit_pe_x86_64_isa_isolation(data: bytes) -> dict[str, object]:
    """Fail-closed full-section PE disassembly ISA audit for shipped x86-64 openlbm.dll."""
    import capstone
    import pefile

    try:
        image = pefile.PE(data=data)
    except pefile.PEFormatError as exc:
        raise RuntimeError("invalid PE member in Windows wheel") from exc
    require(
        image.FILE_HEADER.Machine == 0x8664 and image.OPTIONAL_HEADER.Magic == 0x20B,
        "expected AMD64 PE32+ binary for ISA isolation audit",
    )

    image_base = int(image.OPTIONAL_HEADER.ImageBase)
    exec_sections: dict[str, tuple[int, int, bytes]] = {}
    for section in image.sections:
        if not (section.Characteristics & 0x20000000):
            continue
        sec_name = _decode_pe_section_name(section.Name)
        require(
            sec_name not in exec_sections,
            f"duplicate executable PE section in Windows DLL: {sec_name}",
        )
        virt_size = int(section.Misc_VirtualSize)
        raw_size = int(section.SizeOfRawData)
        span = min(virt_size, raw_size) if virt_size > 0 else raw_size
        code = bytes(section.get_data()[:span])
        require(
            len(code) == span,
            f"truncated executable PE section {sec_name}: expected {span} bytes, got {len(code)}",
        )
        exec_sections[sec_name] = (int(section.VirtualAddress), span, code)

    require(".text" in exec_sections, "missing .text executable PE section")
    require(
        AVX2_SECTION_NAME in exec_sections,
        f"x86_64 PE ISA isolation proof unavailable: missing dedicated {AVX2_SECTION_NAME} section",
    )
    avx2_rva, avx2_span, _ = exec_sections[AVX2_SECTION_NAME]
    require(avx2_span > 0, f"empty {AVX2_SECTION_NAME} executable PE section")

    directory = getattr(image, "DIRECTORY_ENTRY_EXPORT", None)
    if directory is None or not directory.symbols:
        raise RuntimeError("missing public C ABI exports for PE ISA isolation audit")
    exports_in_avx2: list[str] = []
    for item in directory.symbols:
        sec = image.get_section_by_rva(item.address)
        sec_name = _decode_pe_section_name(sec.Name) if sec is not None else ""
        if sec_name == AVX2_SECTION_NAME or (avx2_rva <= item.address < avx2_rva + avx2_span):
            label = (
                item.name.decode("ascii", errors="replace")
                if item.name is not None
                else f"#{item.ordinal}"
            )
            exports_in_avx2.append(label)
    require(
        not exports_in_avx2,
        f"public C ABI exports placed inside {AVX2_SECTION_NAME}: {exports_in_avx2[:5]}",
    )

    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    md.detail = False
    md.skipdata = True

    section_counts: dict[str, tuple[int, int, int, int]] = {}
    leak_samples: dict[str, list[dict[str, object]]] = {}
    for sec_name in sorted(exec_sections):
        sec_rva, span, code = exec_sections[sec_name]
        base_addr = image_base + sec_rva
        total = ymm = fma = disallowed = 0
        decoded_bytes = 0
        for addr, size, mnemonic, op_str in md.disasm_lite(code, base_addr):
            decoded_bytes += size
            if mnemonic == ".byte":
                continue
            total += 1
            offset = addr - base_addr
            first_byte = code[offset] if 0 <= offset < span else -1
            has_ymm, has_fma, reasons = _classify_disallowed_x86_64_insn(
                mnemonic, op_str, first_byte
            )
            if has_ymm:
                ymm += 1
            if has_fma:
                fma += 1
            if reasons:
                disallowed += 1
                if sec_name != AVX2_SECTION_NAME:
                    samples = leak_samples.setdefault(sec_name, [])
                    if len(samples) < 5:
                        samples.append(
                            {
                                "address": f"0x{addr:x}",
                                "instruction": f"{mnemonic} {op_str}".strip(),
                                "categories": list(reasons),
                            }
                        )
        require(
            decoded_bytes == span,
            f"incomplete PE disassembly of {sec_name}: decoded {decoded_bytes} of {span} bytes",
        )
        section_counts[sec_name] = (total, ymm, fma, disallowed)

    leaks = {
        sec: {"counts": counts, "samples": leak_samples.get(sec, [])}
        for sec, counts in section_counts.items()
        if sec != AVX2_SECTION_NAME and counts[3] > 0
    }
    require(
        not leaks,
        f"disallowed VEX/YMM/FMA/F16C/MOVBE/BMI1/BMI2/LZCNT instructions leaked outside "
        f"{AVX2_SECTION_NAME}: {leaks}",
    )

    require(section_counts[".text"][0] > 0, "expected executable instructions in .text section")
    avx2_total, avx2_ymm, avx2_fma, _ = section_counts[AVX2_SECTION_NAME]
    require(
        avx2_total > 0 and avx2_ymm > 0 and avx2_fma > 0,
        f"expected YMM+FMA instructions in {AVX2_SECTION_NAME}, "
        f"got {section_counts[AVX2_SECTION_NAME]}",
    )

    summary: dict[str, object] = {
        "avx2_section": AVX2_SECTION_NAME,
        "exec_sections": sorted(exec_sections),
        "avx2_instructions": avx2_total,
        "avx2_ymm_instructions": avx2_ymm,
        "avx2_fma_instructions": avx2_fma,
        "non_avx2_leaks": 0,
    }
    print(f"Verified Windows PE x86_64 ISA isolation: {summary}")
    return summary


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
    slots: set[int] = set()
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
        proof.get("schema_version") == 2 and proof.get("runtime_mode") == RUNTIME_MODE,
        "invalid stable MSVC repair proof",
    )
    toolset = proof.get("toolset")
    require(
        isinstance(toolset, str) and re.fullmatch(r"14\.\d+\.\d+", toolset) is not None,
        "unknown stable MSVC toolset",
    )
    major, minor, patch = (int(part) for part in toolset.split("."))
    expected_linker = [major, minor]
    require(
        proof.get("raw_linker") == expected_linker,
        "invalid stable MSVC repair proof",
    )
    toolset_floor = (major, minor, patch, 0)
    compilers = proof.get("compilers", {})
    require(set(compilers) == {"cl.exe", "link.exe"}, "missing actual compiler/linker provenance")
    for name, family in (("cl.exe", [19, minor]), ("link.exe", [14, minor])):
        file_version = compilers[name].get("file_version", [])
        require(
            isinstance(file_version, list)
            and len(file_version) == 4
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
    for name, spec in redist.items():
        version = spec.get("version")
        require(
            isinstance(version, list)
            and len(version) == 4
            and all(type(x) is int and x >= 0 for x in version)
            and version[:2] == expected_linker,
            f"invalid {name} FileVersion",
        )
        require(re.fullmatch(r"[0-9a-f]{64}", str(spec.get("sha256"))), f"invalid {name} SHA-256")
        require(
            tuple(version) >= toolset_floor,
            f"{name} FileVersion older than selected toolset release",
        )
    iat = proof.get("iat", {})
    expected_dlls = {NATIVE, *RUNTIME_MEMBERS.values()}
    require(set(iat) == expected_dlls, "invalid IAT image inventory")
    for member, metadata in iat.items():
        size = metadata.get("size_of_image")
        require(type(size) is int and 0 < size <= 2**32, f"invalid PE image size: {member}")
        groups = metadata.get("imports", {})
        require(set(groups) <= RUNTIMES, f"invalid IAT import group: {member}")
        slots: set[int] = set()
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
    require(
        not iat[RUNTIME_MEMBERS["vcomp140.dll"]]["imports"],
        "OpenMP DLL unexpectedly imports dynamic CRT/OpenMP",
    )
    require(proof.get("exports") == expected_c_exports(), "invalid public C ABI export proof")
    isa_proof = proof.get("isa_isolation")
    require(
        isinstance(isa_proof, dict)
        and isa_proof.get("avx2_section") == AVX2_SECTION_NAME
        and isinstance(isa_proof.get("exec_sections"), list)
        and ".text" in isa_proof["exec_sections"]
        and AVX2_SECTION_NAME in isa_proof["exec_sections"]
        and type(isa_proof.get("avx2_instructions")) is int
        and isa_proof["avx2_instructions"] > 0
        and type(isa_proof.get("avx2_ymm_instructions")) is int
        and isa_proof["avx2_ymm_instructions"] > 0
        and type(isa_proof.get("avx2_fma_instructions")) is int
        and isa_proof["avx2_fma_instructions"] > 0
        and isa_proof.get("non_avx2_leaks") == 0,
        "invalid Windows PE ISA isolation proof",
    )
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
        require(
            actual_c_exports(native_data) == proof["exports"],
            "actual public C ABI export proof mismatch",
        )
        require(
            audit_pe_x86_64_isa_isolation(native_data) == isa_proof,
            "actual Windows PE ISA isolation audit does not match proof",
        )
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


def verify_boundary_ownership(openlbm, np):
    # Test opaque create/destroy and borrowed error text from independently
    # created handles on two host threads, with Python-owned input/output arrays.
    # The DLL must never free those buffers or require the host CRT allocator.
    from concurrent.futures import ThreadPoolExecutor

    def worker(seed):
        for i in range(4):
            with openlbm.DryLBM(truncation=3, nlev=2, num_threads=1) as model:
                lib = model._lib
                require(
                    lib.openlbm_apply_operator(model._handle, None, None) != 0,
                    "invalid C ABI input unexpectedly succeeded",
                )
                borrowed = lib.openlbm_last_error(model._handle)
                require(
                    bool(borrowed) and b"null pointer" in borrowed, "borrowed C ABI error missing"
                )
                copied = bytes(borrowed)
                x = np.zeros(model.state_size, dtype=np.float64)
                x[1] = (seed + i + 1) * 1e-6
                before = x.copy()
                y = np.full_like(x, np.nan)
                pointer = ctypes.POINTER(ctypes.c_double)
                rc = lib.openlbm_apply_operator(
                    model._handle, x.ctypes.data_as(pointer), y.ctypes.data_as(pointer)
                )
                require(
                    rc == 0 and np.array_equal(x, before) and np.isfinite(y).all(),
                    "C ABI caller-owned buffer check failed",
                )
                require(not lib.openlbm_last_error(model._handle), "C ABI error did not clear")
            require(
                b"null pointer" in copied and np.array_equal(x, before) and np.isfinite(y).all(),
                "caller buffers or copied error invalid after DLL handle destruction",
            )
        return 4

    with ThreadPoolExecutor(max_workers=2) as pool:
        require(sum(pool.map(worker, (0, 1))) == 8, "independent C ABI handle lifecycle failed")
    print(
        "Verified 8 C ABI handle lifecycles with independent threads, "
        "borrowed errors, and caller-owned arrays"
    )


def verify_live_schur_cutoff(openlbm, np):
    """Host process environment updates must reach the already-loaded private CRT DLL."""
    import os

    key = "OPENLBM_SCHUR_CUTOFF"
    original = os.environ.get(key)
    try:
        with openlbm.DryLBM(truncation=12, nlev=5, num_threads=1) as model:
            shape = (model.nlev, model.nlat, model.nlon)
            u = np.broadcast_to(15.0 * np.cos(np.radians(model.lat))[None, :, None], shape).copy()
            v = np.zeros_like(u)
            temp = np.broadcast_to((250.0 + 10.0 * model.sigma)[:, None, None], shape).copy()
            ps = np.full(shape[1:], 100000.0)
            f_warm = np.zeros(model.state_size, dtype=np.float64)
            f_warm[0] = 1e-5

            def footprint():
                model.set_basic_state(u=u, v=v, T=temp, ps=ps)
                model.solve_steady_spec(f_warm, max_iter=1)
                return model.memory_bytes

            os.environ[key] = "0"
            small = footprint()
            os.environ[key] = str(model.truncation)
            full = footprint()
            require(small < full, f"live cutoff ignored after native DLL load: {small} >= {full}")
            for value in ("-1", "0junk", "", "9" * 63, "0" * 64, "\uff10"):
                os.environ[key] = value
                require(footprint() == full, f"invalid/bounded cutoff changed policy: {value!r}")
            os.environ.pop(key, None)
            require(footprint() == full, "deleting cutoff did not restore default")
            os.environ[key] = "  +0"
            require(footprint() == small, "restoring live cutoff did not reduce memory")
            print("Verified live Windows process cutoff after DLL load:", small, full)
    finally:
        if original is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original


def verify_live_transient_policy(openlbm, np):
    """The additive constructor disables all steady modes without changing L or integration."""
    with (
        openlbm.DryLBM(truncation=7, nlev=3, num_threads=1) as regular,
        openlbm.DryLBM(truncation=7, nlev=3, num_threads=1, transient_only=True) as transient,
    ):
        require(not regular.transient_only and transient.transient_only, "transient policy lost")
        shape = (regular.nlev, regular.nlat, regular.nlon)
        u = np.broadcast_to(12.0 * np.cos(np.radians(regular.lat))[None, :, None], shape).copy()
        x = np.zeros(regular.state_size)
        x[1] = 1e-6
        f = np.zeros_like(x)
        f[1] = 1e-8
        for model in (regular, transient):
            model.set_basic_state(u=u)
        require(regular.memory_bytes == transient.memory_bytes, "cold model memory differs")
        require(
            np.array_equal(regular.apply_operator(x), transient.apply_operator(x)),
            "transient operator differs",
        )
        for scheme in ("rk4", "semi_implicit"):
            args = dict(x0_spec=x, f_spec=f, dt=60.0, nsteps=2, scheme=scheme)
            expected, _ = regular.integrate_spec(**args)
            actual, _ = transient.integrate_spec(**args)
            require(np.array_equal(expected, actual), "transient integration differs")
        footprint = transient.memory_bytes
        regular.solve_steady_spec(f, max_iter=1)
        require(regular.memory_bytes > footprint, "ordinary preconditioner did not warm")
        for solver in ("gmres", "bicgstab", "gmres_lowmem", "gcrodr"):
            for solve in (
                lambda solver=solver: transient.solve_steady_spec(f * 0, solver=solver),
                lambda solver=solver: transient.solve_steady(solver=solver),
            ):
                try:
                    solve()
                except RuntimeError as exc:
                    require("transient-only" in str(exc), "incorrect steady policy error")
                else:
                    raise RuntimeError("transient-only handle accepted a steady solve")
        transient._check(transient._core.set_precond_max_bytes(transient._handle, 16 * 1024 * 1024))
        require(
            transient._core.get_precond_max_bytes(transient._handle) == 16 * 1024 * 1024,
            "transient budget was not stored",
        )
        require(transient.memory_bytes == footprint, "transient handle built steady tables")
        for model in (regular, transient):
            model.set_basic_state(u=u * 0.5)
        require(regular.memory_bytes == transient.memory_bytes, "transient rebind differs")
    print("Verified transient-only constructor, rejection, rebind, and native integration")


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
        data = native.read_bytes()
        require(actual_c_exports(data) == proof["exports"], "installed C ABI export mismatch")
        metadata, linker = parse_pe_evidence(data, native=True)
        require(
            metadata == proof["iat"][NATIVE] and linker == proof["raw_linker"],
            "installed native PE differs from exact proof",
        )
        name = "vcomp140.dll"
        require(set(metadata["imports"]) == {name}, "native DLL runtime import inventory changed")
        targets = parse_import_targets(data)
        require(
            set(targets) == {name} and set(targets[name]) == set(metadata["imports"][name]),
            "incomplete actual native OpenMP IAT symbols",
        )
        owners = set()
        for rva in metadata["imports"][name]:
            address = ctypes.c_void_p.from_address(model._core.lib._handle + rva).value
            owner, path = bound_owner(address)
            require(
                path == expected_runtime[name],
                f"OpenMP runtime was not loaded from the exact wheel: {path}",
            )
            symbol = targets[name][rva]
            require(
                export_address(owner, symbol) == address,
                f"incorrect actual OpenMP import binding: {symbol!r}",
            )
            owners.add(owner)
        require(len(owners) == 1, "multiple actual OpenMP runtime modules")
        runtime = expected_runtime[name]
        runtime_data = runtime.read_bytes()
        require(
            sha(runtime_data) == proof["redist"][name]["sha256"],
            "actual OpenMP runtime SHA-256 mismatch",
        )
        runtime_metadata, version = parse_pe_evidence(
            runtime_data, native=False, expected_name=name
        )
        require(
            runtime_metadata == proof["iat"][RUNTIME_MEMBERS[name]]
            and not runtime_metadata["imports"]
            and version == proof["redist"][name]["version"],
            "actual OpenMP runtime PE differs from exact proof",
        )
        print(
            "Actual OpenMP binding:",
            json.dumps(
                {
                    "path": str(runtime),
                    "version": version,
                    "sha256": sha(runtime_data),
                    "verified_iat_slots": len(targets[name]),
                    "native_exports": len(proof["exports"]),
                    "runtime_mode": RUNTIME_MODE,
                }
            ),
            flush=True,
        )
    verify_boundary_ownership(openlbm, np)
    verify_live_schur_cutoff(openlbm, np)
    verify_live_transient_policy(openlbm, np)
    print("Windows C ABI-only static CRT and exact original OpenMP IAT verified on", sys.version)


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
