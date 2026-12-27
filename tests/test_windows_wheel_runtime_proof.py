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
REPAIR_SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/repair_windows_wheel.py"
BUILD_CMD = Path(__file__).resolve().parents[1] / ".github/scripts/build_windows_wheel.cmd"
NATIVE = "openlbm/openlbm.dll"
RUNTIMES = ("vcomp140.dll",)


def _load():
    spec = importlib.util.spec_from_file_location("verify_windows_wheel_runtime", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_repair(monkeypatch, pe_factory):
    import sys
    from types import SimpleNamespace as Obj

    verify_module = _load()
    monkeypatch.setitem(sys.modules, "verify_windows_wheel_runtime", verify_module)
    monkeypatch.setitem(sys.modules, "pefile", Obj(PE=pe_factory, PEFormatError=ValueError))
    spec = importlib.util.spec_from_file_location("repair_windows_wheel", REPAIR_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _make_case(tmp_path: Path, *, mangled: bool = False, minor: int = 44, patch: int = 35207):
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
        "schema_version": 2,
        "runtime_mode": "static-crt-c-abi-only",
        "exports": _load().expected_c_exports(),
        "raw_linker": [14, minor],
        "toolset": f"14.{minor}.{patch}",
        "compilers": {
            "cl.exe": {"file_version": [19, minor, patch + 23, 0], "sha256": "a" * 64},
            "link.exe": {"file_version": [14, minor, patch + 23, 0], "sha256": "b" * 64},
        },
        "repaired_sha256": _sha(wheel.read_bytes()),
        "native_sha256": _sha(files[NATIVE]),
        "notice_sha256": _sha(notice),
        "vendored_redist_bytes": "exact unmodified",
        "redist": {
            name: {"sha256": _sha(name.encode()), "version": [14, minor, patch + 4, 0]}
            for name in RUNTIMES
        },
        "iat": {
            NATIVE: {
                "size_of_image": 4096,
                "imports": {"vcomp140.dll": [8, 16]},
            },
            **{"openlbm.libs/" + name: {"size_of_image": 4096, "imports": {}} for name in RUNTIMES},
        },
        "isa_isolation": {
            "base_section": ".lbmbase",
            "avx2_section": ".lbmavx2",
            "exec_sections": [".lbmavx2", ".lbmbase", ".text"],
            "audited_sections": [".lbmavx2", ".lbmbase"],
            "unverified_sections": [".text"],
            "crt_text_mode": "static-crt-isolated",
            "audit_scope": "project-sections-only",
            "coverage_status": "partial-project-sections-only",
            "exec_section_bytes": {
                ".lbmavx2": 1024,
                ".lbmbase": 3072,
                ".text": 8192,
            },
            "exec_bytes_total": 12288,
            "exec_bytes_audited": 4096,
            "exec_bytes_unverified": 8192,
            "exec_bytes_decoded": 4096,
            "exec_bytes_skipped": 0,
            "exec_bytes_uncovered": 0,
            "base_instructions": 1200,
            "avx2_instructions": 400,
            "avx2_ymm_instructions": 120,
            "avx2_fma_instructions": 45,
            "non_avx2_leaks": 0,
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
    monkeypatch.setattr(module, "actual_c_exports", lambda _: immutable["exports"])
    monkeypatch.setattr(
        module, "audit_pe_x86_64_isa_isolation", lambda _data: immutable["isa_isolation"]
    )
    return module


@pytest.mark.parametrize(
    "minor,patch",
    [
        (44, 35207),
        (45, 35300),
        (50, 36000),
    ],
)
def test_exact_unmodified_archive_proof(tmp_path: Path, monkeypatch, minor: int, patch: int):
    wheel, proof, spec = _make_case(tmp_path, minor=minor, patch=patch)
    assert _fixture_pe_verifier(monkeypatch, spec).validate_archive(wheel, proof) == spec


@pytest.mark.parametrize(
    "problem,expected",
    [
        ("invalid-toolset-major", "unknown stable MSVC toolset"),
        ("invalid-toolset-format", "unknown stable MSVC toolset"),
        ("raw-linker-mismatch", "invalid stable MSVC repair proof"),
        ("cl-minor-mismatch", "unexpected actual cl.exe version proof"),
        ("cl-major-mismatch", "unexpected actual cl.exe version proof"),
        ("link-minor-mismatch", "unexpected actual link.exe version proof"),
        ("link-major-mismatch", "unexpected actual link.exe version proof"),
        ("redist-older-minor-mismatch", "invalid vcomp140.dll FileVersion"),
        ("redist-newer-minor-mismatch", "invalid vcomp140.dll FileVersion"),
    ],
)
def test_cross_family_mismatches_fail_closed(
    tmp_path: Path, monkeypatch, problem: str, expected: str
):
    wheel, proof, spec = _make_case(tmp_path, minor=45, patch=35300)
    module = _fixture_pe_verifier(monkeypatch, spec)
    if problem == "invalid-toolset-major":
        spec["toolset"] = "15.0.10000"
    elif problem == "invalid-toolset-format":
        spec["toolset"] = "14.45"
    elif problem == "raw-linker-mismatch":
        spec["raw_linker"] = [14, 44]
    elif problem == "cl-minor-mismatch":
        spec["compilers"]["cl.exe"]["file_version"] = [19, 44, 35323, 0]
    elif problem == "cl-major-mismatch":
        spec["compilers"]["cl.exe"]["file_version"] = [14, 45, 35323, 0]
    elif problem == "link-minor-mismatch":
        spec["compilers"]["link.exe"]["file_version"] = [14, 44, 35323, 0]
    elif problem == "link-major-mismatch":
        spec["compilers"]["link.exe"]["file_version"] = [19, 45, 35323, 0]
    elif problem == "redist-older-minor-mismatch":
        spec["redist"]["vcomp140.dll"]["version"] = [14, 44, 35304, 0]
    elif problem == "redist-newer-minor-mismatch":
        spec["redist"]["vcomp140.dll"]["version"] = [14, 46, 35400, 0]
    proof.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(RuntimeError, match=expected):
        module.validate_archive(wheel, proof)


@pytest.mark.parametrize(
    "problem,expected",
    [
        ("wheel-hash", "repaired wheel SHA-256 mismatch"),
        ("notice-hash", "missing or changed Microsoft runtime NOTICE"),
        ("redist-hash", "official redist SHA-256 mismatch"),
        ("old-toolset", "invalid stable MSVC repair proof"),
        ("unexpected-CRT", "invalid runtime proof inventory"),
        ("runtime-mode", "invalid stable MSVC repair proof"),
        ("missing-export", "invalid public C ABI export proof"),
        ("cpp-export", "invalid public C ABI export proof"),
        ("transitive-runtime", "OpenMP DLL unexpectedly imports dynamic CRT/OpenMP"),
        ("bundled-old-patch", "FileVersion older than selected toolset release"),
        ("incomplete-iat", "native runtime IAT proof is incomplete"),
        ("out-of-range-slot", "invalid IAT slot"),
        ("duplicated-slot", "duplicate IAT slot"),
        ("replaced-in-bounds-slot", "actual native PE IAT/linker does not match proof"),
        ("missing-isa-isolation", "missing PE ISA isolation proof"),
        (
            "isa-claims-complete-with-unverified",
            "coverage_status does not match verified executable regions",
        ),
        (
            "isa-claims-whole-dll-with-unverified",
            "audit_scope does not match verified executable regions",
        ),
        (
            "isa-incomplete-status",
            "coverage_status does not match verified executable regions",
        ),
        ("isa-omits-unverified-from-total", "invalid PE ISA isolation exec_bytes_total proof"),
        ("isa-unverified-bytes-mismatch", "invalid PE ISA isolation exec_bytes_unverified proof"),
        ("isa-extra-unverified-section", "invalid PE ISA isolation unverified_sections proof"),
        ("isa-decoded-mismatch", "incomplete decoded byte coverage"),
        ("isa-skipped-bytes", "skipped disassembly bytes"),
        ("isa-uncovered-bytes", "uncovered disassembly bytes"),
        ("isa-nonzero-leaks", "PE ISA isolation proof reports baseline leaks"),
        ("isa-audit-mismatch", "actual native PE ISA isolation audit does not match proof"),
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
    elif problem == "unexpected-CRT":
        spec["redist"]["msvcp140.dll"] = spec["redist"]["vcomp140.dll"].copy()
    elif problem == "runtime-mode":
        spec["runtime_mode"] = "dynamic-crt"
    elif problem == "missing-export":
        spec["exports"].pop()
    elif problem == "cpp-export":
        spec["exports"].append("?create@Grid@openlbm@@")
    elif problem == "transitive-runtime":
        spec["iat"]["openlbm.libs/vcomp140.dll"]["imports"] = {"vcomp140.dll": [8]}
    elif problem == "bundled-old-patch":
        for item in spec["redist"].values():
            item["version"] = [14, 44, 35206, 0]
    elif problem == "incomplete-iat":
        del spec["iat"][NATIVE]["imports"]["vcomp140.dll"]
    elif problem == "out-of-range-slot":
        spec["iat"][NATIVE]["imports"]["vcomp140.dll"] = [4096]
    elif problem == "duplicated-slot":
        spec["iat"][NATIVE]["imports"]["vcomp140.dll"] = [8, 8]
    elif problem == "replaced-in-bounds-slot":
        spec["iat"][NATIVE]["imports"]["vcomp140.dll"] = [64]
    elif problem == "missing-isa-isolation":
        del spec["isa_isolation"]
    elif problem == "isa-claims-complete-with-unverified":
        spec["isa_isolation"]["coverage_status"] = "complete"
    elif problem == "isa-claims-whole-dll-with-unverified":
        spec["isa_isolation"]["audit_scope"] = "whole-dll"
    elif problem == "isa-incomplete-status":
        spec["isa_isolation"]["coverage_status"] = "best-effort"
    elif problem == "isa-omits-unverified-from-total":
        spec["isa_isolation"]["exec_bytes_total"] = 4096
    elif problem == "isa-unverified-bytes-mismatch":
        spec["isa_isolation"]["exec_bytes_unverified"] = 0
    elif problem == "isa-extra-unverified-section":
        spec["isa_isolation"]["exec_sections"] = [".lbmavx2", ".lbmbase", ".text", ".text2"]
        spec["isa_isolation"]["unverified_sections"] = [".text", ".text2"]
        spec["isa_isolation"]["exec_section_bytes"][".text2"] = 64
        spec["isa_isolation"]["exec_bytes_unverified"] += 64
        spec["isa_isolation"]["exec_bytes_total"] += 64
    elif problem == "isa-decoded-mismatch":
        spec["isa_isolation"]["exec_bytes_decoded"] = 4095
    elif problem == "isa-skipped-bytes":
        spec["isa_isolation"]["exec_bytes_skipped"] = 1
    elif problem == "isa-uncovered-bytes":
        spec["isa_isolation"]["exec_bytes_uncovered"] = 1
    elif problem == "isa-nonzero-leaks":
        spec["isa_isolation"]["non_avx2_leaks"] = 1
    elif problem == "isa-audit-mismatch":
        spec["isa_isolation"]["avx2_fma_instructions"] = 999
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


# Deliberate reviewed inventory; future C ABI additions require explicit review.
# Preserve the exact 61-symbol pre-grid_sizing_mode inventory alongside the
# 62-symbol current inventory so the additive C ABI transition is audited.
EXPECTED_C_EXPORTS_PRE_GRID_SIZING = frozenset(
    """openlbm_apply_operator
openlbm_avx2_analysis_packed_enabled
openlbm_avx2_analysis_panels_enabled
openlbm_commit_prepared_basic_state
openlbm_compute_residual_diagnostics
openlbm_create
openlbm_create_v2
openlbm_create_v2_transient
openlbm_default_config
openlbm_default_config_v2
openlbm_destroy
openlbm_experimental_weak_ft_damping_profiles
openlbm_free_prepared_basic_state
openlbm_get_basic_state_grid
openlbm_get_config_v2
openlbm_get_damping_profiles
openlbm_get_grid
openlbm_get_hdiff_momentum_mode
openlbm_get_nlat
openlbm_get_nlev
openlbm_get_nlon
openlbm_get_nmodes
openlbm_get_num_threads
openlbm_get_precond_max_bytes
openlbm_get_state_size
openlbm_get_truncation
openlbm_get_vertical_grid
openlbm_grid_to_spec_2d
openlbm_grid_to_spec_3d
openlbm_integrate_grid
openlbm_integrate_grid_ex
openlbm_integrate_grid_from_state_ex
openlbm_integrate_skips_null_info
openlbm_integrate_spec
openlbm_integrate_spec_ex
openlbm_is_basic_state_rest
openlbm_is_grid_quadratic
openlbm_is_transient_only
openlbm_last_error
openlbm_memory_bytes
openlbm_prepare_basic_state_grid_checked
openlbm_set_basic_state_grid
openlbm_set_basic_state_grid_checked
openlbm_set_basic_state_grid_ex
openlbm_set_basic_state_rest
openlbm_set_precond_max_bytes
openlbm_solve_steady_grid
openlbm_solve_steady_grid_ex
openlbm_solve_steady_grid_with_norm
openlbm_solve_steady_spec
openlbm_solve_steady_spec_ex
openlbm_solve_steady_spec_with_norm
openlbm_spec_to_grid_2d
openlbm_spec_to_grid_3d
openlbm_state_grid_to_spec
openlbm_state_spec_to_grid
openlbm_supports_solver_type
openlbm_truncate_basic_state
openlbm_uv_to_vordiv
openlbm_version
openlbm_vordiv_to_uv""".split()
)

EXPECTED_C_EXPORTS = EXPECTED_C_EXPORTS_PRE_GRID_SIZING | frozenset(
    {"openlbm_get_grid_sizing_mode"}
)


def test_public_c_abi_inventory():
    assert len(EXPECTED_C_EXPORTS_PRE_GRID_SIZING) == 61
    assert "openlbm_get_grid_sizing_mode" not in EXPECTED_C_EXPORTS_PRE_GRID_SIZING
    assert len(EXPECTED_C_EXPORTS) == 62
    assert EXPECTED_C_EXPORTS - EXPECTED_C_EXPORTS_PRE_GRID_SIZING == {
        "openlbm_get_grid_sizing_mode"
    }
    assert set(_load().expected_c_exports()) == EXPECTED_C_EXPORTS


def _mock_pe(monkeypatch, *, direct=(), delayed=(), export_problem=None, native=True):
    import sys
    from types import SimpleNamespace as Obj

    exports = [
        Obj(name=name.encode(), ordinal=i + 1, forwarder=None, address=0x200 + i * 4)
        for i, name in enumerate(sorted(EXPECTED_C_EXPORTS))
    ]
    if export_problem == "missing":
        exports.pop()
    elif export_problem == "cpp":
        exports.append(
            Obj(
                name=b"?create@Grid@openlbm@@",
                ordinal=len(exports) + 1,
                forwarder=None,
                address=0x500,
            )
        )
    elif export_problem == "ordinal-only":
        exports[-1].name = None
    elif export_problem == "duplicate-ordinal":
        exports[-1].ordinal = exports[0].ordinal
    elif export_problem == "forwarded":
        exports[-1].forwarder = b"OTHER.Func"
    elif export_problem == "data":
        exports[-1].address = 0
    elif export_problem == "out-of-image":
        exports[-1].address = 4096

    def imports(names):
        return [
            Obj(
                dll=name.encode(),
                imports=[Obj(address=0x100000 + 8 * (i + 1), name=b"SomeSymbol", ordinal=None)],
            )
            for i, name in enumerate(names)
        ]

    image = Obj(
        FILE_HEADER=Obj(Machine=0x8664),
        OPTIONAL_HEADER=Obj(
            Magic=0x20B,
            SizeOfImage=4096,
            ImageBase=0x100000,
            MajorLinkerVersion=14,
            MinorLinkerVersion=44,
        ),
        DIRECTORY_ENTRY_EXPORT=Obj(
            symbols=exports,
            struct=Obj(
                NumberOfFunctions=(
                    len(exports) + 1 if export_problem == "extra-ordinal-hole" else len(exports)
                ),
                NumberOfNames=len(exports),
            ),
        ),
        DIRECTORY_ENTRY_IMPORT=imports(direct),
        DIRECTORY_ENTRY_DELAY_IMPORT=imports(delayed),
        get_section_by_rva=lambda rva: Obj(Characteristics=0x20000000 if rva else 0),
    )
    if not native:
        image.VS_FIXEDFILEINFO = [Obj(FileVersionMS=(14 << 16) | 44, FileVersionLS=35211 << 16)]
        image.FileInfo = [[Obj(StringTable=[Obj(entries={b"OriginalFilename": b"VCOMP140.DLL"})])]]
    monkeypatch.setitem(sys.modules, "pefile", Obj(PE=lambda **_: image, PEFormatError=ValueError))
    return image


def test_actual_export_table_requires_all_53_and_exact_omp(monkeypatch):
    module = _load()
    _mock_pe(monkeypatch, direct=("KERNEL32.dll", "vcomp140.dll"))
    assert set(module.actual_c_exports(b"synthetic")) == EXPECTED_C_EXPORTS
    meta, identity = module.parse_pe_evidence(b"synthetic", native=True)
    assert identity == [14, 44] and meta["imports"] == {"vcomp140.dll": [16]}
    _mock_pe(monkeypatch, direct=("KERNEL32.dll",), native=False)
    meta, version = module.parse_pe_evidence(
        b"synthetic", native=False, expected_name="vcomp140.dll"
    )
    assert version == [14, 44, 35211, 0] and not meta["imports"]


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "cpp",
        "ordinal-only",
        "duplicate-ordinal",
        "forwarded",
        "data",
        "extra-ordinal-hole",
        "out-of-image",
    ],
)
def test_export_table_rejects_non_c_abi(monkeypatch, problem):
    module = _load()
    _mock_pe(monkeypatch, export_problem=problem)
    with pytest.raises(RuntimeError, match=r"C ABI|DLL export"):
        module.actual_c_exports(b"synthetic")


@pytest.mark.parametrize(
    "name",
    [
        "msvcp140.dll",
        "vcruntime140_1.dll",
        "msvcrt.dll",
        "ucrtbase.dll",
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "vcomp140d.dll",
        "concrt140.dll",
    ],
)
@pytest.mark.parametrize("delayed", [False, True])
def test_dynamic_crt_and_debug_omp_imports_rejected(monkeypatch, name, delayed):
    module = _load()
    _mock_pe(
        monkeypatch,
        direct=("KERNEL32.dll", "vcomp140.dll")
        if delayed
        else ("KERNEL32.dll", "vcomp140.dll", name),
        delayed=(name,) if delayed else (),
    )
    with pytest.raises(
        RuntimeError, match=r"unreviewed Microsoft runtime import|delayed CRT/OpenMP"
    ):
        module.parse_pe_evidence(b"synthetic", native=True)


def _setup_fake_vs_tree(
    tmp_path: Path,
    monkeypatch,
    *,
    toolset: str = "14.45.35300",
    cl_version: tuple[int, int, int, int] = (19, 45, 35323, 0),
    link_version: tuple[int, int, int, int] = (14, 45, 35323, 0),
    omp_version: tuple[int, int, int, int] = (14, 45, 35304, 0),
    redist_dir_name: str | None = None,
):
    from types import SimpleNamespace as Obj

    vc = tmp_path / "VC"
    tools = vc / "Tools" / "MSVC" / toolset
    bin_dir = tools / "bin" / "Hostx64" / "x64"
    bin_dir.mkdir(parents=True)
    cl_path = bin_dir / "cl.exe"
    link_path = bin_dir / "link.exe"
    cl_path.write_bytes(b"cl")
    link_path.write_bytes(b"link")

    redist_name = redist_dir_name or toolset
    omp_dir = vc / "Redist" / "MSVC" / redist_name / "x64" / "Microsoft.VC143.OpenMP"
    omp_dir.mkdir(parents=True)
    omp_path = omp_dir / "vcomp140.dll"
    omp_path.write_bytes(b"omp")

    versions = {
        b"cl": cl_version,
        b"link": link_version,
        b"omp": omp_version,
    }

    def pe_factory(*, data):
        major, minor, build, rev = versions[data]
        return Obj(
            FILE_HEADER=Obj(Machine=0x8664),
            VS_FIXEDFILEINFO=[
                Obj(FileVersionMS=(major << 16) | minor, FileVersionLS=(build << 16) | rev)
            ],
        )

    module = _load_repair(monkeypatch, pe_factory)
    monkeypatch.setenv("VCINSTALLDIR", str(vc))
    monkeypatch.setenv("VCToolsInstallDir", str(tools))
    monkeypatch.setenv("VCToolsVersion", toolset)
    monkeypatch.setenv("VSCMD_ARG_TGT_ARCH", "x64")
    monkeypatch.setattr(
        module.shutil,
        "which",
        lambda name: str(cl_path if name == "cl.exe" else link_path),
    )
    return module, omp_dir, omp_path


@pytest.mark.parametrize(
    "minor,patch",
    [
        (44, 35207),
        (45, 35300),
        (50, 36000),
    ],
)
def test_repair_discover_redist_accepts_multiple_v14x_families(
    tmp_path: Path, monkeypatch, minor: int, patch: int
):
    module, omp_dir, omp_path = _setup_fake_vs_tree(
        tmp_path,
        monkeypatch,
        toolset=f"14.{minor}.{patch}",
        cl_version=(19, minor, patch + 23, 0),
        link_version=(14, minor, patch + 23, 0),
        omp_version=(14, minor, patch + 4, 0),
    )
    omp, sources, info, compilers = module.discover_redist((14, minor))
    assert omp == omp_dir.resolve()
    assert sources == {"vcomp140.dll": omp_path.resolve()}
    assert info["vcomp140.dll"]["version"] == (14, minor, patch + 4, 0)
    assert compilers["cl.exe"]["file_version"] == (19, minor, patch + 23, 0)
    assert compilers["link.exe"]["file_version"] == (14, minor, patch + 23, 0)


@pytest.mark.parametrize(
    "overrides,linker,expected",
    [
        ({"toolset": "15.0.10000"}, (15, 0), "unknown actual MSVC toolset"),
        ({}, (14, 44), "raw PE linker differs from selected toolset"),
        (
            {"cl_version": (19, 44, 35323, 0)},
            (14, 45),
            r"unexpected actual cl\.exe FileVersion",
        ),
        (
            {"link_version": (14, 44, 35323, 0)},
            (14, 45),
            r"unexpected actual link\.exe FileVersion",
        ),
        (
            {"omp_version": (14, 44, 35304, 0)},
            (14, 45),
            r"vcomp140\.dll version .* does not match toolset",
        ),
        (
            {"omp_version": (14, 46, 35400, 0)},
            (14, 45),
            r"vcomp140\.dll version .* does not match toolset",
        ),
        (
            {"omp_version": (14, 45, 35299, 0)},
            (14, 45),
            r"vcomp140\.dll actual FileVersion .* is older than selected toolset release",
        ),
    ],
)
def test_repair_discover_redist_rejects_mismatches(
    tmp_path: Path, monkeypatch, overrides: dict, linker: tuple[int, int], expected: str
):
    module, _, _ = _setup_fake_vs_tree(tmp_path, monkeypatch, **overrides)
    with pytest.raises(RuntimeError, match=expected):
        module.discover_redist(linker)


def test_windows_wheel_scripts_have_no_hardcoded_1444_or_silent_cmd_exits():
    for path in (REPAIR_SCRIPT, SCRIPT):
        text = path.read_text(encoding="utf-8")
        for forbidden in ("14.44", "19.44", "(14, 44)", "(19, 44)", "[14, 44]", "[19, 44]"):
            assert forbidden not in text, f"Found hardcoded {forbidden!r} in {path.name}"

    cmd_text = BUILD_CMD.read_text(encoding="utf-8")
    assert "Microsoft.VisualStudio.Component.VC.Tools.x86.x64" in cmd_text
    assert "OPENLBM_MSVC_TOOLSET" in cmd_text
    assert "-vcvars_ver=%OPENLBM_MSVC_TOOLSET%" in cmd_text
    assert "14.44" not in cmd_text

    lines = [line.strip() for line in cmd_text.splitlines()]
    exit_indices = [idx for idx, line in enumerate(lines) if "exit /b 1" in line.lower()]
    assert len(exit_indices) >= 10
    for idx in exit_indices:
        assert idx > 0 and lines[idx - 1].startswith(">&2 echo ERROR:"), (
            f"Silent exit /b 1 at line {idx + 1} in {BUILD_CMD.name}"
        )


def _mock_disasm_pe(
    monkeypatch,
    *,
    sections: list[tuple[bytes, int, bytes, int]],
    export_in_avx2: bool = False,
    export_in_text: bool = False,
    imports: tuple[str, ...] = ("KERNEL32.dll", "vcomp140.dll"),
):
    """Build a synthetic PE32+ image object backed by real x86-64 machine code bytes."""
    import sys
    from types import SimpleNamespace as Obj

    pe_sections = []
    for raw_name, rva, code, chars in sections:
        padded_name = raw_name.ljust(8, b"\x00")[:8]
        pe_sections.append(
            Obj(
                Name=padded_name,
                VirtualAddress=rva,
                Misc_VirtualSize=len(code),
                SizeOfRawData=len(code),
                Characteristics=chars,
                get_data=lambda _rva, length, _code=code: _code[:length],
            )
        )

    def get_section_by_rva(rva: int):
        for sec in pe_sections:
            end = sec.VirtualAddress + max(sec.Misc_VirtualSize, sec.SizeOfRawData, 1)
            if sec.VirtualAddress <= rva < end:
                return sec
        return None

    text_sec = next((s for s in pe_sections if s.Name.rstrip(b"\x00") == b".text"), pe_sections[0])
    base_sec = next((s for s in pe_sections if s.Name.rstrip(b"\x00") == b".lbmbase"), text_sec)
    avx2_sec = next((s for s in pe_sections if s.Name.rstrip(b"\x00") == b".lbmavx2"), None)
    exports = [
        Obj(
            name=name.encode(),
            ordinal=i + 1,
            forwarder=None,
            address=base_sec.VirtualAddress + (i % max(len(base_sec.get_data(0, 1024)), 1)),
        )
        for i, name in enumerate(sorted(EXPECTED_C_EXPORTS))
    ]
    if export_in_avx2 and avx2_sec is not None:
        exports[0].address = avx2_sec.VirtualAddress
    if export_in_text:
        exports[0].address = text_sec.VirtualAddress

    image = Obj(
        FILE_HEADER=Obj(Machine=0x8664),
        OPTIONAL_HEADER=Obj(
            Magic=0x20B,
            SizeOfImage=0x10000,
            ImageBase=0x180000000,
            AddressOfEntryPoint=text_sec.VirtualAddress,
        ),
        sections=pe_sections,
        DIRECTORY_ENTRY_IMPORT=[Obj(dll=name.encode(), imports=[]) for name in imports],
        DIRECTORY_ENTRY_EXPORT=Obj(
            symbols=exports,
            struct=Obj(NumberOfFunctions=len(exports), NumberOfNames=len(exports)),
        ),
        get_section_by_rva=get_section_by_rva,
    )
    monkeypatch.setitem(sys.modules, "pefile", Obj(PE=lambda **_: image, PEFormatError=ValueError))
    return image


# Real x86-64 machine code sequences for cross-platform Capstone audit testing.
_SSE2_CODE = bytes.fromhex("660f58c1c3")  # addpd xmm0, xmm1; ret
_AVX2_FMA_CODE = bytes.fromhex(
    "c5fd58c1"  # vaddpd ymm0, ymm0, ymm1
    "c4e2f5b8c2"  # vfmadd231pd ymm0, ymm1, ymm2
    "c5f877c3"  # vzeroupper; ret
)
_AVX2_NO_FMA_CODE = bytes.fromhex("c5fd58c1c5f877c3")  # vaddpd ymm0, ymm0, ymm1; vzeroupper; ret


def test_pe_isa_audit_passes_clean_static_crt_lbmbase_and_lbmavx2(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    # Static-CRT (/MT) .text contains Microsoft CRT runtime-dispatched AVX2/FMA3 routines,
    # while OpenLBM baseline code in .lbmbase is strictly SSE2 and AVX2 code is in .lbmavx2.
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _AVX2_FMA_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
            (b".rdata", 0x4000, b"\xc5\xfd\x58\xc1", 0x40000040),  # non-executable data ignored
        ],
    )
    summary = module.audit_pe_x86_64_isa_isolation(b"synthetic")
    audited_bytes = len(_SSE2_CODE) + len(_AVX2_FMA_CODE)
    unverified_bytes = len(_AVX2_FMA_CODE)
    assert summary == {
        "base_section": ".lbmbase",
        "avx2_section": ".lbmavx2",
        "exec_sections": [".lbmavx2", ".lbmbase", ".text"],
        "audited_sections": [".lbmavx2", ".lbmbase"],
        "unverified_sections": [".text"],
        "crt_text_mode": "static-crt-isolated",
        "audit_scope": "project-sections-only",
        "coverage_status": "partial-project-sections-only",
        "exec_section_bytes": {
            ".lbmavx2": len(_AVX2_FMA_CODE),
            ".lbmbase": len(_SSE2_CODE),
            ".text": len(_AVX2_FMA_CODE),
        },
        "exec_bytes_total": audited_bytes + unverified_bytes,
        "exec_bytes_audited": audited_bytes,
        "exec_bytes_unverified": unverified_bytes,
        "exec_bytes_decoded": audited_bytes,
        "exec_bytes_skipped": 0,
        "exec_bytes_uncovered": 0,
        "base_instructions": 2,
        "avx2_instructions": 4,
        "avx2_ymm_instructions": 2,
        "avx2_fma_instructions": 1,
        "non_avx2_leaks": 0,
    }


def test_pe_isa_audit_dynamic_crt_isolates_crt_text_and_rejects_lbmbase_leak(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _AVX2_FMA_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
        ],
        imports=("KERNEL32.dll", "VCRUNTIME140.dll", "vcomp140.dll"),
    )
    summary = module.audit_pe_x86_64_isa_isolation(b"synthetic")
    assert summary["crt_text_mode"] == "dynamic-crt-isolated"
    assert summary["audited_sections"] == [".lbmavx2", ".lbmbase"]
    assert summary["unverified_sections"] == [".text"]
    assert summary["audit_scope"] == "project-sections-only"
    assert summary["coverage_status"] == "partial-project-sections-only"
    assert summary["exec_bytes_unverified"] == len(_AVX2_FMA_CODE)
    assert summary["exec_bytes_total"] == (
        summary["exec_bytes_audited"] + summary["exec_bytes_unverified"]
    )

    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _AVX2_FMA_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
        ],
        imports=("KERNEL32.dll", "VCRUNTIME140.dll", "vcomp140.dll"),
    )
    with pytest.raises(RuntimeError, match=r"\.lbmbase.*vaddpd"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_rejects_missing_lbmbase_section(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x2000, _AVX2_FMA_CODE, 0x60000020),
        ],
    )
    with pytest.raises(RuntimeError, match=r"missing dedicated \.lbmbase section"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_rejects_missing_lbmavx2_section(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
        ],
    )
    with pytest.raises(RuntimeError, match=r"missing dedicated \.lbmavx2 section"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_rejects_missing_fma_in_lbmavx2(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_NO_FMA_CODE, 0x60000020),
        ],
    )
    with pytest.raises(RuntimeError, match=r"expected YMM\+FMA instructions in \.lbmavx2"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_rejects_export_inside_lbmavx2(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
        ],
        export_in_avx2=True,
    )
    with pytest.raises(RuntimeError, match=r"DLL export resides inside \.lbmavx2"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_rejects_c_abi_export_outside_lbmbase(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
        ],
        export_in_text=True,
    )
    with pytest.raises(RuntimeError, match=r"C ABI export must reside inside \.lbmbase"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


@pytest.mark.parametrize(
    "label,leaked_hex,expected_mnemonic",
    [
        ("vex-vzeroupper", "c5f877", "vzeroupper"),
        ("ymm-vaddpd", "c5fd58c1", "vaddpd"),
        ("fma-vfmadd231pd", "c4e2f5b8c2", "vfmadd231pd"),
        ("f16c-vcvtph2ps", "c4e27913c1", "vcvtph2ps"),
        ("movbe", "0f38f000", "movbe"),
        ("bmi1-andn", "c4e270f2c2", "andn"),
        ("bmi1-tzcnt", "f30fbcc1", "tzcnt"),
        ("bmi2-bzhi", "c4e270f5c2", "bzhi"),
        ("lzcnt", "f30fbdc1", "lzcnt"),
    ],
)
def test_pe_isa_audit_rejects_disallowed_instructions_outside_lbmavx2(
    monkeypatch, label: str, leaked_hex: str, expected_mnemonic: str
):
    pytest.importorskip("capstone")
    module = _load()
    leaked_code = _SSE2_CODE + bytes.fromhex(leaked_hex) + b"\xc3"
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, leaked_code, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
        ],
    )
    with pytest.raises(RuntimeError, match=rf"\.lbmbase.*{expected_mnemonic}"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_rejects_leak_in_extra_exec_section(monkeypatch):
    pytest.importorskip("capstone")
    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
            (b".text2", 0x4000, bytes.fromhex("0f38f000c3"), 0x60000020),
        ],
    )
    with pytest.raises(RuntimeError, match=r"\.text2.*movbe"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_fails_closed_when_capstone_missing(monkeypatch):
    import sys

    module = _load()
    monkeypatch.setitem(sys.modules, "capstone", None)
    with pytest.raises(RuntimeError, match="missing pefile or capstone"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


@pytest.mark.parametrize(
    "label,section_name,bad_code",
    [
        ("invalid-opcode-in-lbmbase", b".lbmbase", _SSE2_CODE + bytes.fromhex("06") + b"\xc3"),
        ("truncated-vex-in-lbmbase", b".lbmbase", _SSE2_CODE + bytes.fromhex("c4e2")),
        ("invalid-opcode-in-lbmavx2", b".lbmavx2", _AVX2_FMA_CODE + bytes.fromhex("06")),
    ],
)
def test_pe_isa_audit_rejects_incomplete_disassembly_skipped_bytes(
    monkeypatch, label: str, section_name: bytes, bad_code: bytes
):
    pytest.importorskip("capstone")
    module = _load()
    sections = [
        (b".text", 0x1000, _SSE2_CODE, 0x60000020),
        (b".lbmbase", 0x2000, bad_code if section_name == b".lbmbase" else _SSE2_CODE, 0x60000020),
        (
            b".lbmavx2",
            0x3000,
            bad_code if section_name == b".lbmavx2" else _AVX2_FMA_CODE,
            0x60000020,
        ),
    ]
    _mock_disasm_pe(monkeypatch, sections=sections)
    with pytest.raises(RuntimeError, match=r"audit inconclusive: incomplete disassembly coverage"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_pe_isa_audit_rejects_early_disassembly_stop(monkeypatch):
    import sys
    from types import SimpleNamespace as Obj

    module = _load()
    _mock_disasm_pe(
        monkeypatch,
        sections=[
            (b".text", 0x1000, _SSE2_CODE, 0x60000020),
            (b".lbmbase", 0x2000, _SSE2_CODE, 0x60000020),
            (b".lbmavx2", 0x3000, _AVX2_FMA_CODE, 0x60000020),
        ],
    )

    class _TruncatingCs:
        def __init__(self, _arch, _mode):
            self.skipdata = False

        def disasm_lite(self, code: bytes, offset: int):
            if offset == 0x2000:
                # Stop after the first instruction, leaving the trailing `ret` uncovered.
                return [(0x2000, 4, "addpd", "xmm0, xmm1")]
            return [
                (0x3000, 4, "vaddpd", "ymm0, ymm0, ymm1"),
                (0x3004, 5, "vfmadd231pd", "ymm0, ymm1, ymm2"),
                (0x3009, 3, "vzeroupper", ""),
                (0x300C, 1, "ret", ""),
            ]

    monkeypatch.setitem(
        sys.modules,
        "capstone",
        Obj(CS_ARCH_X86=0, CS_MODE_64=0, Cs=_TruncatingCs),
    )
    with pytest.raises(RuntimeError, match=r"incomplete disassembly coverage.*uncovered tail"):
        module.audit_pe_x86_64_isa_isolation(b"synthetic")


def test_repair_windows_wheel_reuses_shared_verifier_helpers(monkeypatch):
    import sys

    repair_module = _load_repair(monkeypatch, lambda **_: None)
    verify_module = sys.modules["verify_windows_wheel_runtime"]

    for name in ("NATIVE", "RUNTIMES", "require", "sha", "verify_record"):
        assert getattr(repair_module, name) is getattr(verify_module, name)

    assert not hasattr(repair_module, "ALLOWED")
    assert not hasattr(repair_module, "inspect_record")


@pytest.mark.parametrize(
    "record_text,expected",
    [
        (
            "openlbm/openlbm.dll,sha256=abc\nopenlbm-0.1.0.dist-info/RECORD,,\n",
            "malformed RECORD row",
        ),
        (
            "openlbm/openlbm.dll,sha256=abc,6,extra\nopenlbm-0.1.0.dist-info/RECORD,,\n",
            "malformed RECORD row",
        ),
        (
            f"{NATIVE},sha256="
            + base64.urlsafe_b64encode(hashlib.sha256(b"native").digest()).decode().rstrip("=")
            + ",06\nopenlbm-0.1.0.dist-info/RECORD,,\n",
            f"bad RECORD hash: {NATIVE}",
        ),
    ],
)
def test_repair_windows_wheel_rejects_malformed_record_rows(
    tmp_path: Path, monkeypatch, record_text: str, expected: str
):
    repair_module = _load_repair(monkeypatch, lambda **_: None)
    monkeypatch.setattr(repair_module.sys, "platform", "win32")

    wheel = tmp_path / "openlbm-0.1.0-py3-none-win_amd64.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(NATIVE, b"native")
        z.writestr("openlbm-0.1.0.dist-info/RECORD", record_text.encode("utf-8"))

    with pytest.raises(RuntimeError, match=expected):
        repair_module.repair(wheel, tmp_path / "repaired")
