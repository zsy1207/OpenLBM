"""Unit tests for .github/scripts/smoke_test_wheel.py."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "smoke_test_wheel.py"


def _load_smoke_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_test_wheel", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_wheel(path: Path, entries: Sequence[str] | Mapping[str, str | bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        if isinstance(entries, Mapping):
            for entry, data in entries.items():
                zf.writestr(entry, data)
        else:
            for entry in entries:
                zf.writestr(entry, b"")
    return path


def test_find_wheel_single_and_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_smoke_module()
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    wheel = _make_wheel(
        wheel_dir / "openlbm-0.1.0-py3-none-manylinux_2_28_x86_64.whl",
        ["openlbm/__init__.py", "openlbm/libopenlbm.so"],
    )

    assert mod.find_wheel(wheel_dir) == wheel.resolve()

    monkeypatch.chdir(tmp_path)
    found = mod.find_wheel(Path("wheelhouse"))
    assert found.is_absolute()
    assert found == wheel.resolve()


def test_find_wheel_missing_raises(tmp_path: Path) -> None:
    mod = _load_smoke_module()
    # Non-matching wheel filename should be ignored
    _make_wheel(tmp_path / "otherpkg-0.1.0-py3-none-any.whl", ["otherpkg/__init__.py"])

    with pytest.raises(RuntimeError, match="Expected 1 py3-none wheel"):
        mod.find_wheel(tmp_path)


def test_find_wheel_duplicate_raises(tmp_path: Path) -> None:
    mod = _load_smoke_module()
    _make_wheel(tmp_path / "openlbm-0.1.0-py3-none-manylinux_2_28_x86_64.whl", [])
    _make_wheel(tmp_path / "openlbm-0.1.0-py3-none-win_amd64.whl", [])

    with pytest.raises(RuntimeError, match="Expected 1 py3-none wheel"):
        mod.find_wheel(tmp_path)


@pytest.mark.parametrize(
    ("platform", "expected_lib", "wrong_lib"),
    [
        ("linux", "openlbm/libopenlbm.so", "openlbm/openlbm.dll"),
        ("win32", "openlbm/openlbm.dll", "openlbm/libopenlbm.so"),
    ],
)
def test_check_wheel_contents_platform_library(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    expected_lib: str,
    wrong_lib: str,
) -> None:
    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "platform", platform)

    good_wheel = _make_wheel(
        tmp_path / f"openlbm-0.1.0-py3-none-{platform}.whl",
        ["openlbm/__init__.py", expected_lib],
    )
    mod.check_wheel_contents(good_wheel)

    bad_wheel = _make_wheel(
        tmp_path / f"openlbm-0.1.0-py3-none-{platform}_bad.whl",
        ["openlbm/__init__.py", wrong_lib],
    )
    with pytest.raises(RuntimeError, match=expected_lib):
        mod.check_wheel_contents(bad_wheel)


def test_check_wheel_contents_delvewheel_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "platform", "win32")

    repaired_wheel = _make_wheel(
        tmp_path / "openlbm-0.1.0-py3-none-win_amd64.whl",
        {
            "openlbm/__init__.py": "# start delvewheel patch\n__version__ = '0.1.0'\n",
            "openlbm/openlbm.dll": b"",
            "openlbm.libs/VCOMP140-a1b2c3d4.dll": b"",
        },
    )
    mod.check_wheel_contents(repaired_wheel, check_delvewheel=True)

    missing_vcomp_wheel = _make_wheel(
        tmp_path / "openlbm-0.1.0-py3-none-win_amd64_novcomp.whl",
        {
            "openlbm/__init__.py": "# start delvewheel patch\n",
            "openlbm/openlbm.dll": b"",
            "openlbm.libs/vcomp140.dll": b"",
        },
    )
    with pytest.raises(RuntimeError, match="vcomp140-\\*\\.dll"):
        mod.check_wheel_contents(missing_vcomp_wheel, check_delvewheel=True)

    missing_patch_wheel = _make_wheel(
        tmp_path / "openlbm-0.1.0-py3-none-win_amd64_nopatch.whl",
        {
            "openlbm/__init__.py": "__version__ = '0.1.0'\n",
            "openlbm/openlbm.dll": b"",
            "openlbm.libs/vcomp140-deadbeef.dll": b"",
        },
    )
    with pytest.raises(RuntimeError, match="delvewheel DLL loader patch"):
        mod.check_wheel_contents(missing_patch_wheel, check_delvewheel=True)

    # Without check_delvewheel (e.g. sdist-to-wheel), plain openlbm.dll is sufficient
    mod.check_wheel_contents(missing_patch_wheel, check_delvewheel=False)


def test_check_wheel_contents_delvewheel_ignored_on_linux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "platform", "linux")

    linux_wheel = _make_wheel(
        tmp_path / "openlbm-0.1.0-py3-none-manylinux_2_28_x86_64.whl",
        ["openlbm/__init__.py", "openlbm/libopenlbm.so"],
    )
    mod.check_wheel_contents(linux_wheel, check_delvewheel=True)


def test_clean_env_strips_pythonpath_case_insensitively() -> None:
    mod = _load_smoke_module()
    cleaned = mod.clean_env(
        {
            "PATH": "/usr/bin",
            "PYTHONPATH": "/repo/python",
            "PythonPath": "/other/python",
            "pythonpath": "/lower/python",
            "OPENLBM_TEST": "1",
        }
    )
    assert cleaned == {"PATH": "/usr/bin", "OPENLBM_TEST": "1"}


@pytest.mark.parametrize(
    ("platform", "bundled_lib", "expected_bin_dir", "expected_python", "expected_cli"),
    [
        ("linux", "openlbm/libopenlbm.so", "bin", "python", "openlbm"),
        ("win32", "openlbm/openlbm.dll", "Scripts", "python.exe", "openlbm.exe"),
    ],
)
def test_verify_wheel_orchestration_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    bundled_lib: str,
    expected_bin_dir: str,
    expected_python: str,
    expected_cli: str,
) -> None:
    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("PYTHONPATH", "/should/be/stripped")
    monkeypatch.setenv("PythonPath", "/also/stripped")
    monkeypatch.setenv("KEEP_ME", "yes")

    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    wheel = _make_wheel(
        wheel_dir / "openlbm-0.1.0-py3-none-test.whl",
        ["openlbm/__init__.py", bundled_lib],
    )

    recorded: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        recorded.append((list(cmd), dict(kwargs)))

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    label = "Sdist-to-wheel 'quoted'"
    mod.verify_wheel(wheel_dir, label=label)

    assert len(recorded) == 6

    # 1. venv creation
    assert recorded[0][0][:3] == [sys.executable, "-m", "venv"]
    assert recorded[0][1]["check"] is True

    # 2. pip upgrade
    pip_upgrade_cmd, pip_upgrade_kw = recorded[1]
    assert Path(pip_upgrade_cmd[0]).parts[-2:] == (expected_bin_dir, expected_python)
    assert pip_upgrade_cmd[1:] == ["-m", "pip", "install", "--upgrade", "pip"]
    assert pip_upgrade_kw["check"] is True

    # 3. wheel installation
    pip_install_cmd, pip_install_kw = recorded[2]
    assert pip_install_cmd[1:] == ["-m", "pip", "install", str(wheel.resolve())]
    assert pip_install_kw["check"] is True

    # 4. DryLBM smoke test receives label via sys.argv (not interpolated into code)
    smoke_cmd, smoke_kw = recorded[3]
    assert Path(smoke_cmd[0]).parts[-2:] == (expected_bin_dir, expected_python)
    assert smoke_cmd[1] == "-c"
    assert smoke_cmd[2] == mod.SMOKE_CODE
    assert smoke_cmd[3] == label
    assert label not in smoke_cmd[2]
    assert smoke_kw["check"] is True
    assert smoke_kw["cwd"] is not None

    # 5 & 6. CLI checks
    help_cmd, help_kw = recorded[4]
    assert Path(help_cmd[0]).parts[-2:] == (expected_bin_dir, expected_cli)
    assert help_cmd[1:] == ["--help"]
    assert help_kw["check"] is True

    info_cmd, info_kw = recorded[5]
    assert Path(info_cmd[0]).parts[-2:] == (expected_bin_dir, expected_cli)
    assert info_cmd[1:] == ["info", "-T", "7", "-L", "5"]
    assert info_kw["check"] is True

    # Every isolated venv command strips PYTHONPATH case-insensitively
    for _, kwargs in recorded[1:]:
        env = kwargs["env"]
        assert isinstance(env, dict)
        assert all(k.upper() != "PYTHONPATH" for k in env)
        assert env.get("KEEP_ME") == "yes"


def test_parse_args_and_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_smoke_module()

    args_default = mod.parse_args(["--wheel-dir", str(tmp_path)])
    assert args_default.wheel_dir == tmp_path
    assert args_default.label == "Wheel"
    assert args_default.check_delvewheel is False

    args_custom = mod.parse_args(
        ["--wheel-dir", str(tmp_path), "--label", "Sdist-to-wheel", "--check-delvewheel"]
    )
    assert args_custom.wheel_dir == tmp_path
    assert args_custom.label == "Sdist-to-wheel"
    assert args_custom.check_delvewheel is True

    with pytest.raises(SystemExit) as exc_info:
        mod.parse_args([])
    assert exc_info.value.code == 2

    called: list[tuple[Path, str, bool]] = []
    monkeypatch.setattr(
        mod,
        "verify_wheel",
        lambda wheel_dir, label="Wheel", *, check_delvewheel=False: called.append(
            (wheel_dir, label, check_delvewheel)
        ),
    )
    rc = mod.main(["--wheel-dir", str(tmp_path), "--label", "Custom", "--check-delvewheel"])
    assert rc == 0
    assert called == [(tmp_path, "Custom", True)]


def test_verify_wheel_windows_repaired_and_sdist_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both Windows paths: repaired cibuildwheel (delvewheel) and raw sdist-to-wheel."""
    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "platform", "win32")

    recorded: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        recorded.append((list(cmd), dict(kwargs)))

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    # 1. Raw sdist-to-wheel artifact (no delvewheel): fails with check_delvewheel=True before venv,
    #    passes with check_delvewheel=False.
    sdist_wheel_dir = tmp_path / "sdist-wheelhouse"
    sdist_wheel_dir.mkdir()
    _make_wheel(
        sdist_wheel_dir / "openlbm-0.1.0-py3-none-win_amd64.whl",
        {
            "openlbm/__init__.py": "__version__ = '0.1.0'\n",
            "openlbm/openlbm.dll": b"",
        },
    )

    with pytest.raises(RuntimeError, match="vcomp140-\\*\\.dll"):
        mod.verify_wheel(sdist_wheel_dir, label="Wheel", check_delvewheel=True)
    assert recorded == []

    mod.verify_wheel(sdist_wheel_dir, label="Sdist-to-wheel", check_delvewheel=False)
    assert len(recorded) == 6
    assert recorded[3][0][3] == "Sdist-to-wheel"

    # 2. Repaired cibuildwheel artifact (delvewheel): passes with check_delvewheel=True.
    recorded.clear()
    repaired_wheel_dir = tmp_path / "wheelhouse"
    repaired_wheel_dir.mkdir()
    _make_wheel(
        repaired_wheel_dir / "openlbm-0.1.0-py3-none-win_amd64.whl",
        {
            "openlbm/__init__.py": "# start delvewheel patch\n__version__ = '0.1.0'\n",
            "openlbm/openlbm.dll": b"",
            "openlbm.libs/vcomp140-0123abcd.dll": b"",
        },
    )

    mod.verify_wheel(repaired_wheel_dir, label="Wheel", check_delvewheel=True)
    assert len(recorded) == 6
    assert recorded[3][0][3] == "Wheel"


def test_ci_workflow_enables_delvewheel_check_only_for_cibuildwheel() -> None:
    """CI enables --check-delvewheel for cibuildwheel artifacts only (not sdist-to-wheel)."""
    ci_path = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"
    text = ci_path.read_text(encoding="utf-8")
    try:
        import yaml

        workflow = yaml.safe_load(text)
        steps = workflow["jobs"]["build-wheels"]["steps"]
        cibw_run = next(
            step["run"] for step in steps if "cibuildwheel artifact" in step.get("name", "")
        )
        sdist_run = next(step["run"] for step in steps if "sdist-to-wheel" in step.get("name", ""))
    except ModuleNotFoundError:
        sections = text.split("- name: ")
        cibw_run = next(s for s in sections if "cibuildwheel artifact" in s.splitlines()[0])
        sdist_run = next(s for s in sections if "sdist-to-wheel" in s.splitlines()[0])

    assert "smoke_test_wheel.py" in cibw_run
    assert "--check-delvewheel" in cibw_run

    assert "smoke_test_wheel.py" in sdist_run
    assert "--check-delvewheel" not in sdist_run


def test_smoke_code_verifies_metadata_python_native_version_parity(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SMOKE_CODE asserts metadata, Python, and native library version parity."""
    import importlib.metadata

    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "argv", ["smoke_test_wheel", "ParityCheck"])

    exec(compile(mod.SMOKE_CODE, "<smoke_code>", "exec"), {})  # noqa: S102
    out = capsys.readouterr().out
    expected_version = importlib.metadata.version("openlbm")
    assert (
        f"ParityCheck smoke test passed: {expected_version} {expected_version} {expected_version}"
        in out
    )

    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.0.0-mismatch")
    with pytest.raises(AssertionError, match=r"0\.0\.0-mismatch"):
        exec(compile(mod.SMOKE_CODE, "<smoke_code>", "exec"), {})  # noqa: S102


def test_clean_env_strips_openlbm_lib_case_insensitively() -> None:
    mod = _load_smoke_module()
    cleaned = mod.clean_env(
        {
            "PATH": "/usr/bin",
            "OPENLBM_LIB": "/tmp/custom/libopenlbm.so",
            "openlbm_lib": "/tmp/other/openlbm.dll",
            "OPENLBM_TEST": "1",
        }
    )
    assert cleaned == {"PATH": "/usr/bin", "OPENLBM_TEST": "1"}


@pytest.mark.parametrize(
    ("platform", "good_name", "bad_name"),
    [
        (
            "linux",
            "openlbm-0.1.0-py3-none-manylinux_2_28_x86_64.whl",
            "openlbm-0.2.0-py3-none-manylinux_2_28_x86_64.whl",
        ),
        (
            "win32",
            "openlbm-0.1.0-py3-none-win_amd64.whl",
            "openlbm-0.1.0-py3-none-win32.whl",
        ),
    ],
)
def test_check_wheel_filename_validates_version_and_platform(
    platform: str,
    good_name: str,
    bad_name: str,
) -> None:
    mod = _load_smoke_module()
    mod.check_wheel_filename(Path(good_name), "0.1.0", platform=platform)
    with pytest.raises(RuntimeError, match="Expected"):
        mod.check_wheel_filename(Path(bad_name), "0.1.0", platform=platform)


def test_verify_wheel_expected_version_and_windows_runtime_omp_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "platform", "win32")

    recorded: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        recorded.append((list(cmd), dict(kwargs)))

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    _make_wheel(
        wheel_dir / "openlbm-0.1.0-py3-none-win_amd64.whl",
        {
            "openlbm/__init__.py": "# start delvewheel patch\n__version__ = '0.1.0'\n",
            "openlbm/openlbm.dll": b"",
            "openlbm.libs/vcomp140-deadbeef.dll": b"",
        },
    )

    with pytest.raises(RuntimeError, match=r"Expected openlbm-9\.9\.9-py3-none-win_amd64\.whl"):
        mod.verify_wheel(
            wheel_dir,
            label="Release wheel",
            check_delvewheel=True,
            expected_version="9.9.9",
        )
    assert recorded == []

    mod.verify_wheel(
        wheel_dir,
        label="Release wheel",
        check_delvewheel=True,
        expected_version="0.1.0",
    )
    assert len(recorded) == 6
    smoke_env = recorded[3][1]["env"]
    assert isinstance(smoke_env, dict)
    assert smoke_env["OPENLBM_SMOKE_EXPECTED_VERSION"] == "0.1.0"
    assert smoke_env["OPENLBM_SMOKE_EXPECTED_LIB_NAME"] == "openlbm.dll"
    assert smoke_env["OPENLBM_SMOKE_EXPECTED_OPENMP_DLL"] == "vcomp140-deadbeef.dll"
    assert smoke_env["OPENLBM_SMOKE_VENV_ROOT"]


def test_smoke_code_enforces_expected_version_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_smoke_module()
    monkeypatch.setattr(sys, "argv", ["smoke_test_wheel", "ReleaseCheck"])
    monkeypatch.setenv("OPENLBM_SMOKE_EXPECTED_VERSION", "9.9.9-mismatch")
    with pytest.raises(AssertionError, match=r"9\.9\.9-mismatch"):
        exec(compile(mod.SMOKE_CODE, "<smoke_code>", "exec"), {})  # noqa: S102


def test_release_workflow_uses_shared_smoke_helper() -> None:
    release_path = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "release.yml"
    text = release_path.read_text(encoding="utf-8")
    try:
        import yaml

        workflow = yaml.safe_load(text)
        steps = workflow["jobs"]["build-wheels"]["steps"]
        smoke_run = next(
            step["run"] for step in steps if "Smoke-test built wheel" in step.get("name", "")
        )
    except ModuleNotFoundError:
        sections = text.split("- name: ")
        smoke_run = next(s for s in sections if "Smoke-test built wheel" in s.splitlines()[0])

    assert ".github/scripts/smoke_test_wheel.py" in smoke_run
    assert "--check-delvewheel" in smoke_run
    assert "--expected-version" in smoke_run
