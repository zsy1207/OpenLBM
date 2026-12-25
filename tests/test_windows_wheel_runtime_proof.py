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
RUNTIMES = ("vcomp140.dll",)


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
        "schema_version": 2,
        "runtime_mode": "static-crt-c-abi-only",
        "exports": _load().expected_c_exports(),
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
                "imports": {"vcomp140.dll": [8, 16]},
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
    monkeypatch.setattr(module, "actual_c_exports", lambda _: immutable["exports"])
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
EXPECTED_C_EXPORTS = frozenset(
    """openlbm_apply_operator
openlbm_compute_residual_diagnostics
openlbm_create
openlbm_create_v2
openlbm_create_v2_transient
openlbm_default_config
openlbm_default_config_v2
openlbm_destroy
openlbm_experimental_weak_ft_damping_profiles
openlbm_get_basic_state_grid
openlbm_get_damping_profiles
openlbm_get_grid
openlbm_get_hdiff_momentum_mode
openlbm_get_nlat
openlbm_get_nlev
openlbm_get_nlon
openlbm_get_nmodes
openlbm_get_precond_max_bytes
openlbm_get_state_size
openlbm_get_truncation
openlbm_get_vertical_grid
openlbm_grid_to_spec_2d
openlbm_grid_to_spec_3d
openlbm_integrate_grid
openlbm_integrate_grid_ex
openlbm_integrate_spec
openlbm_integrate_spec_ex
openlbm_is_grid_quadratic
openlbm_last_error
openlbm_memory_bytes
openlbm_set_basic_state_grid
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
openlbm_truncate_basic_state
openlbm_uv_to_vordiv
openlbm_version
openlbm_vordiv_to_uv""".split()
)


def test_public_c_abi_inventory():
    assert len(EXPECTED_C_EXPORTS) == 48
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
    elif export_problem == "missing-transient":
        exports = [entry for entry in exports if entry.name != b"openlbm_create_v2_transient"]
    elif export_problem == "cpp":
        exports.append(
            Obj(
                name=b"?create@Grid@openlbm@@",
                ordinal=len(EXPECTED_C_EXPORTS) + 1,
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
                NumberOfFunctions=len(exports)
                + (1 if export_problem == "extra-ordinal-hole" else 0),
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


def test_actual_export_table_requires_all_48_and_exact_omp(monkeypatch):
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
        "missing-transient",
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
