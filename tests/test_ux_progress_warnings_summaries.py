"""Tests for Python-layer progress reporting, clean CLI warnings, rich summaries, and __all__."""

from __future__ import annotations

import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import openlbm
import pytest
from conftest import make_gill_heating, resolve_openlbm_cli
from openlbm import DryLBM, SolveInfo
from openlbm.cli import main as cli_main
from openlbm.io import read_netcdf, write_netcdf

_DEPRECATED_CORE_SYMBOLS = (
    "OPENLBM_CONFIG_V2_ABI_VERSION",
    "OpenLBMConfig",
    "OpenLBMConfigV2",
    "OpenLBMSolveInfo",
    "OpenLBMSolveInfoEx",
    "OpenLBMResidualDiagnostics",
    "OpenLBMLib",
    "find_library",
)


def test_public_all_preserves_deprecated_ctypes_symbols_with_deprecation_shim() -> None:
    import openlbm.core as core_mod

    public_dir = dir(openlbm)
    for sym in _DEPRECATED_CORE_SYMBOLS:
        assert sym in openlbm.__all__, f"{sym} should remain in openlbm.__all__ during deprecation"
        assert sym in public_dir, f"{sym} should remain in dir(openlbm) during deprecation"
        direct = getattr(core_mod, sym)
        with pytest.warns(DeprecationWarning, match=f"{sym}.*openlbm\\.core"):
            shimmed = getattr(openlbm, sym)
        assert shimmed is direct

    wildcard_ns: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        exec("from openlbm import *", wildcard_ns)  # noqa: S102
    dep_messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    for sym in _DEPRECATED_CORE_SYMBOLS:
        assert sym in wildcard_ns
        assert wildcard_ns[sym] is getattr(core_mod, sym)
        assert any(sym in msg for msg in dep_messages)

    with pytest.raises(AttributeError, match="no attribute"):
        _ = openlbm._definitely_nonexistent_openlbm_attr


def test_solve_info_summary_str_and_repr_html() -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        steady_info = model.solve_steady(forcing_T=Q, tol=1e-6, max_iter=50)["info"]
        assert isinstance(steady_info, SolveInfo)

        summary = steady_info.summary()
        assert str(steady_info) == summary
        assert "SolveInfo (steady)" in summary
        assert "Convergence:" in summary
        assert "Residuals:" in summary
        assert "Timing:" in summary
        assert "per_variable_rel:" in summary
        assert "elapsed_sec:" in summary
        assert "residual_norm: energy_scaled" in summary

        html_out = steady_info._repr_html_()
        assert "<table" in html_out
        assert "SolveInfo (steady)" in html_out
        assert "Convergence" in html_out
        assert "Residuals" in html_out
        assert "Timing" in html_out
        assert "per_variable_rel" in html_out

        # Ensure repr() remains untouched single-line format
        r = repr(steady_info)
        assert "\n" not in r
        assert r.startswith("SolveInfo(")

        trans_info = model.integrate(
            forcing_T=Q, dt=600.0, nsteps=4, output_interval=2, include_initial=True
        )["info"]
        trans_summary = trans_info.summary()
        assert str(trans_info) == trans_summary
        assert "SolveInfo (transient)" in trans_summary
        assert "scheme: semi_implicit" in trans_summary
        assert "nsteps: 4" in trans_summary
        assert "output_interval: 2" in trans_summary
        assert "<table" in trans_info._repr_html_()


def test_drylbm_summary_str_and_repr_html_open_closed_partial() -> None:
    model = DryLBM(
        truncation=4,
        nlev=2,
        damping_preset="experimental_weak_ft",
        transient_only=True,
    )
    try:
        mem_bytes = model.memory_bytes
        summary = model.summary()
        assert str(model) == summary
        assert "DryLBM (T4L2, open)" in summary
        assert f"nlat: {model.nlat}" in summary
        assert f"nlon: {model.nlon}" in summary
        assert "damping_preset: experimental_weak_ft" in summary
        assert "transient_only: True" in summary
        assert f"{mem_bytes:,} bytes" in summary

        html_out = model._repr_html_()
        assert "<table" in html_out
        assert "DryLBM (T4L2, open)" in html_out
        assert "damping_preset" in html_out
        assert "experimental_weak_ft" in html_out
        assert "transient_only" in html_out
        assert "memory_bytes" in html_out
    finally:
        model.close()

    closed_summary = model.summary()
    assert "DryLBM (T4L2, closed)" in closed_summary
    assert "n/a (closed)" in closed_summary
    assert "n/a (closed)" in model._repr_html_()

    partial = DryLBM.__new__(DryLBM)
    partial_summary = partial.summary()
    assert "DryLBM (uninitialized, closed)" in partial_summary
    assert "<table" in partial._repr_html_()


def test_solve_steady_progress_callback_and_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        events: list[dict[str, Any]] = []
        res = model.solve_steady(forcing_T=Q, tol=1e-6, max_iter=50, progress=events.append)
        assert res["info"].converged
        assert [e["event"] for e in events] == ["start", "done"]
        assert events[0]["mode"] == "steady"
        assert events[0]["truncation"] == 4
        assert events[0]["nlev"] == 2
        assert events[0]["solver"] == "gmres"
        assert events[1]["converged"] is True
        assert events[1]["iterations"] == res["info"].iterations
        assert events[1]["elapsed_sec"] >= 0.0

        capsys.readouterr()
        model.solve_steady(forcing_T=Q, tol=1e-6, max_iter=50, progress=True)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "openlbm: solving T4L2" in captured.err
        assert "openlbm: solve converged" in captured.err

        model.solve_steady(forcing_T=Q, tol=1e-6, max_iter=50, progress=False)
        captured_silent = capsys.readouterr()
        assert captured_silent.out == ""
        assert captured_silent.err == ""

        with pytest.raises(TypeError, match="progress must be a bool or callable"):
            model.solve_steady(forcing_T=Q, progress="yes")  # type: ignore[arg-type]


def test_integrate_progress_single_snapshot_and_trajectory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        # Single-snapshot: progress=callback preserves the direct single native call bit-for-bit
        ref = model.integrate(forcing_T=Q, dt=600.0, nsteps=10, progress=False)
        events: list[dict[str, Any]] = []
        with_cb = model.integrate(forcing_T=Q, dt=600.0, nsteps=10, progress=events.append)

        assert "time" not in with_cb
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_array_equal(with_cb[key], ref[key])
        assert with_cb["info"].nsteps == 10
        assert with_cb["info"].iterations == ref["info"].iterations == 10
        assert with_cb["info"].matvecs == ref["info"].matvecs
        assert with_cb["info"].output_interval is None
        assert [e["event"] for e in events] == ["start", "done"]
        assert events[0]["step"] == 0
        assert events[1]["step"] == 10
        assert events[1]["sim_time_sec"] == pytest.approx(6000.0)
        assert events[1]["elapsed_sec"] >= 0.0
        assert events[1]["converged"] is True

        # Single-snapshot with progress=True writes start/done status and elapsed time to stderr
        capsys.readouterr()
        with_true = model.integrate(forcing_T=Q, dt=600.0, nsteps=6, progress=True)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "openlbm: integrating (" in captured.err
        assert "openlbm: integrated 6/6 steps" in captured.err
        assert "elapsed=" in captured.err
        ref6 = model.integrate(forcing_T=Q, dt=600.0, nsteps=6, progress=False)
        for key in ("u", "v", "vor", "div", "T", "ps"):
            np.testing.assert_array_equal(with_true[key], ref6[key])

        # Zero-step integration with progress
        zero_events: list[dict[str, Any]] = []
        zero_res = model.integrate(forcing_T=Q, dt=600.0, nsteps=0, progress=zero_events.append)
        assert zero_res["info"].nsteps == 0
        assert [e["event"] for e in zero_events] == ["start", "done"]

        # Multi-step trajectory mode
        traj_events: list[dict[str, Any]] = []
        traj = model.integrate(
            forcing_T=Q,
            dt=600.0,
            nsteps=12,
            output_interval=4,
            progress=traj_events.append,
        )
        assert traj["time"].shape == (4,)
        assert [e["event"] for e in traj_events] == ["start", "step", "step", "step", "done"]
        assert [e["step"] for e in traj_events if e["event"] == "step"] == [4, 8, 12]

        with pytest.raises(TypeError, match="progress must be a bool or callable"):
            model.integrate(forcing_T=Q, dt=600.0, nsteps=2, progress=123)  # type: ignore[arg-type]

        # Combining #273 trajectory restart options with progress callback
        restart_events: list[dict[str, Any]] = []
        restarted = model.integrate(
            forcing_T=Q,
            initial_state=traj,
            initial_time_index=-1,
            dt=600.0,
            nsteps=4,
            progress=restart_events.append,
        )
        assert restarted["info"].nsteps == 4
        assert restart_events[0]["event"] == "start"
        assert restart_events[-1]["event"] == "done"

        with pytest.raises(ValueError, match="initial_time_index"):
            model.integrate(
                forcing_T=Q,
                initial_state=traj,
                initial_time_index=99,
                dt=600.0,
                nsteps=4,
                progress=True,
            )


def test_progress_callback_enforces_lifecycle_and_basic_state_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. solve_steady: closing model in 'start' callback aborts before native dispatch
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        called = False

        def fail_if_called(*args: Any, **kwargs: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError("native steady solve should not be called after close()")

        monkeypatch.setattr(model, "_dispatch_steady_solve", fail_if_called)

        def close_on_start(ev: dict[str, Any]) -> None:
            if ev["event"] == "start":
                model.close()

        with pytest.raises(RuntimeError, match="closed by progress callback during solve_steady"):
            model.solve_steady(forcing_T=Q, tol=1e-6, max_iter=10, progress=close_on_start)
        assert not called

    # 2. solve_steady: mutating basic state in 'start' callback aborts before native dispatch
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        called = False

        def fail_if_called_bs(*args: Any, **kwargs: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError("native steady solve should not be called after basic-state edit")

        monkeypatch.setattr(model, "_dispatch_steady_solve", fail_if_called_bs)

        def mutate_on_start(ev: dict[str, Any]) -> None:
            if ev["event"] == "start":
                model.set_basic_state_rest()

        with pytest.raises(
            RuntimeError, match="basic state was modified by progress callback during solve_steady"
        ):
            model.solve_steady(forcing_T=Q, tol=1e-6, max_iter=10, progress=mutate_on_start)
        assert not called

    # 3. integrate (single-snapshot zero-initial): closing on 'start' aborts before native work
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        called = False

        def fail_if_int_called(*args: Any, **kwargs: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError("native integrate should not be called after close()")

        monkeypatch.setattr(model, "_dispatch_integrate", fail_if_int_called)

        def close_int_start(ev: dict[str, Any]) -> None:
            if ev["event"] == "start":
                model.close()

        with pytest.raises(RuntimeError, match="closed by progress callback during integrate"):
            model.integrate(forcing_T=Q, dt=600.0, nsteps=6, progress=close_int_start)
        assert not called

    # 4. integrate (single-snapshot zero-initial): mutating basic state on 'start' aborts cleanly
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        def mutate_int_start(ev: dict[str, Any]) -> None:
            if ev["event"] == "start":
                model.set_basic_state_rest()

        with pytest.raises(
            RuntimeError, match="basic state was modified by progress callback during integrate"
        ):
            model.integrate(forcing_T=Q, dt=600.0, nsteps=6, progress=mutate_int_start)

    # 5. integrate (single-snapshot with initial_state): closing on 'start' aborts cleanly
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        init_state = model.integrate(forcing_T=Q, dt=600.0, nsteps=2)

        def close_restart_start(ev: dict[str, Any]) -> None:
            if ev["event"] == "start":
                model.close()

        with pytest.raises(RuntimeError, match="closed by progress callback during integrate"):
            model.integrate(
                forcing_T=Q,
                initial_state=init_state,
                dt=600.0,
                nsteps=4,
                progress=close_restart_start,
            )

    # 6. integrate (trajectory): closing on 'start' aborts before initial snapshot / native work
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)

        def close_traj_start(ev: dict[str, Any]) -> None:
            if ev["event"] == "start":
                model.close()

        with pytest.raises(RuntimeError, match="closed by progress callback during integrate"):
            model.integrate(
                forcing_T=Q, dt=600.0, nsteps=6, output_interval=2, progress=close_traj_start
            )

    # 7. integrate (trajectory): closing on first 'step' aborts before next chunk
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        closed_steps: list[int] = []

        def close_traj_step(ev: dict[str, Any]) -> None:
            if ev["event"] == "step":
                closed_steps.append(ev["step"])
                model.close()

        with pytest.raises(RuntimeError, match="closed by progress callback during integrate"):
            model.integrate(
                forcing_T=Q, dt=600.0, nsteps=6, output_interval=2, progress=close_traj_step
            )
        assert closed_steps == [2]

    # 8. integrate (trajectory): mutating basic state on first 'step' aborts before next chunk
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        traj_steps: list[int] = []

        def mutate_traj_step(ev: dict[str, Any]) -> None:
            if ev["event"] == "step":
                traj_steps.append(ev["step"])
                model.set_basic_state_rest()

        with pytest.raises(
            RuntimeError, match="basic state was modified by progress callback during integrate"
        ):
            model.integrate(
                forcing_T=Q, dt=600.0, nsteps=6, output_interval=2, progress=mutate_traj_step
            )
        assert traj_steps == [2]


def test_cli_integrate_progress_verbose_quiet(
    tmp_io_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_int.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    out_nc = tmp_io_dir / "out_int.nc"

    # Non-TTY default (--progress auto): clean stderr, summary on stdout
    monkeypatch.setattr("openlbm.cli._stderr_is_tty", lambda: False)
    rc = cli_main(
        [
            "integrate",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--dt",
            "600",
            "--nsteps",
            "6",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Integrated T4L2" in cap.out
    assert cap.err == ""

    # --progress on emits start/done progress on stderr and keeps stdout clean
    rc = cli_main(
        [
            "integrate",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--dt",
            "600",
            "--nsteps",
            "6",
            "--progress",
            "on",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Integrated T4L2" in cap.out
    assert "openlbm: integrating" not in cap.out
    assert "openlbm: integrating (" in cap.err
    assert "openlbm: integrated 6/6 steps" in cap.err
    assert "elapsed=" in cap.err

    # --verbose enables progress on non-TTY stderr
    rc = cli_main(
        [
            "integrate",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--dt",
            "600",
            "--nsteps",
            "4",
            "--output-interval",
            "2",
            "--verbose",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Integrated T4L2" in cap.out
    assert "openlbm: step 2/4" in cap.err
    assert "openlbm: step 4/4" in cap.err

    # --quiet suppresses all progress output even on TTY or with --progress on
    monkeypatch.setattr("openlbm.cli._stderr_is_tty", lambda: True)
    rc = cli_main(
        [
            "integrate",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--dt",
            "600",
            "--nsteps",
            "4",
            "--progress",
            "on",
            "--quiet",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Integrated T4L2" in cap.out
    assert cap.err == ""


def test_cli_solve_tty_heartbeat_quiet_and_nonconverged_prefix(
    tmp_io_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_solve.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    out_nc = tmp_io_dir / "out_solve.nc"

    # Simulate a slow solve on a TTY to verify start line + heartbeat + completion line on stderr
    orig_solve = DryLBM.solve_steady

    def slow_solve(self: DryLBM, *args: Any, **kwargs: Any) -> dict[str, Any]:
        time.sleep(0.08)
        return orig_solve(self, *args, **kwargs)

    monkeypatch.setattr(DryLBM, "solve_steady", slow_solve)
    monkeypatch.setattr("openlbm.cli._stderr_is_tty", lambda: True)
    monkeypatch.setattr("openlbm.cli._HEARTBEAT_INTERVAL_SEC", 0.02)

    rc = cli_main(
        [
            "solve",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--tol",
            "1e-6",
            "--max-iter",
            "50",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Solved T4L2" in cap.out
    assert "openlbm: solving T4L2" not in cap.out
    assert "openlbm: solving T4L2" in cap.err
    assert "elapsed " in cap.err
    assert "openlbm: solve converged" in cap.err

    # --quiet keeps stderr silent even on TTY
    rc = cli_main(
        [
            "solve",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--tol",
            "1e-6",
            "--max-iter",
            "50",
            "--quiet",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Solved T4L2" in cap.out
    assert cap.err == ""

    # Non-converged solve uses standardized 'openlbm: warning:' prefix
    monkeypatch.setattr(DryLBM, "solve_steady", orig_solve)
    monkeypatch.setattr("openlbm.cli._stderr_is_tty", lambda: False)
    rc = cli_main(
        [
            "solve",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(out_nc),
            "--tol",
            "1e-15",
            "--max-iter",
            "1",
            "--allow-nonconverged",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "openlbm: warning: gmres did not converge" in cap.err
    assert "Warning:" not in cap.err


def test_cli_warnings_clean_format_and_single_conversion_warning(tmp_io_dir: Path) -> None:
    import netCDF4

    cli = resolve_openlbm_cli()
    nc_in = tmp_io_dir / "model_bs.nc"
    nc_out = tmp_io_dir / "converted.nc"
    with DryLBM(truncation=4, nlev=2) as model:
        model.to_netcdf(nc_in)
    with netCDF4.Dataset(nc_in, "a") as ds:
        ds.createDimension("depth", 3)
        ds.createVariable("soil", "f8", ("depth", "lat", "lon"))[:] = 280.0

    # Subprocess run without --debug: single clean 'openlbm: warning:' line, no file paths
    proc = subprocess.run(
        [*cli, "convert", str(nc_in), str(nc_out)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"convert failed:\n{proc.stderr}"
    warning_lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(warning_lines) == 1, f"Expected 1 consolidated warning, got:\n{proc.stderr}"
    assert warning_lines[0].startswith("openlbm: warning: ")
    assert "not on the sigma levels" in warning_lines[0] and "soil" in warning_lines[0]
    assert ".py:" not in proc.stderr
    assert "UserWarning:" not in proc.stderr

    # With --debug, raw Python warning format (path + UserWarning) is preserved
    proc_dbg = subprocess.run(
        [*cli, "--debug", "convert", str(nc_in), str(tmp_io_dir / "model_bs_dbg.nc")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_dbg.returncode == 0
    assert "UserWarning:" in proc_dbg.stderr

    # Verify warnings.formatwarning is restored after in-process cli_main() calls
    orig_fw = warnings.formatwarning
    rc = cli_main(["info", "-T", "4", "-L", "2"])
    assert rc == 0
    assert warnings.formatwarning is orig_fw

    rc_err = cli_main(["integrate", "-T", "4", "-L", "2", "--output", str(tmp_io_dir / "x.nc")])
    assert rc_err == 1
    assert warnings.formatwarning is orig_fw


def test_integrate_progress_numerical_and_failure_parity(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Progress reporting must never alter numerical arrays, SolveInfo, or failure semantics."""
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        init_state = model.integrate(forcing_T=Q, dt=600.0, nsteps=3, progress=False)

        # 1. Normal cases: bit-for-bit array parity across schemes, restart, and trajectory
        cases: list[dict[str, Any]] = [
            {"scheme": "semi_implicit", "dt": 1800.0, "nsteps": 24, "output_interval": None},
            {"scheme": "rk4", "dt": 600.0, "nsteps": 12, "output_interval": None},
            {
                "scheme": "semi_implicit",
                "dt": 1800.0,
                "nsteps": 12,
                "initial_state": init_state,
                "output_interval": None,
            },
            {"scheme": "semi_implicit", "dt": 1800.0, "nsteps": 12, "output_interval": 4},
        ]
        for kwargs in cases:
            ref = model.integrate(forcing_T=Q, progress=False, **kwargs)
            cb_events: list[dict[str, Any]] = []
            with_cb = model.integrate(forcing_T=Q, progress=cb_events.append, **kwargs)
            capsys.readouterr()
            with_true = model.integrate(forcing_T=Q, progress=True, **kwargs)
            capsys.readouterr()

            for candidate in (with_cb, with_true):
                assert candidate.keys() == ref.keys()
                for key in ("u", "v", "vor", "div", "T", "ps"):
                    np.testing.assert_array_equal(candidate[key], ref[key])
                if "time" in ref:
                    np.testing.assert_array_equal(candidate["time"], ref["time"])
                assert candidate["info"].converged == ref["info"].converged
                assert candidate["info"].iterations == ref["info"].iterations
                assert candidate["info"].matvecs == ref["info"].matvecs
                assert candidate["info"].rel_residual == ref["info"].rel_residual
                assert candidate["info"].abs_residual == ref["info"].abs_residual

        # 2. Intentionally non-convergent / unstable single-snapshot integration:
        #    progress=False, progress=True, and progress=callback must all return the same
        #    non-converged result (never raising a state-validation ValueError).
        unstable_kwargs = {"scheme": "rk4", "dt": 1e6, "nsteps": 50}
        ref_bad = model.integrate(forcing_T=Q, progress=False, **unstable_kwargs)
        assert ref_bad["info"].converged is False

        bad_events: list[dict[str, Any]] = []
        cb_bad = model.integrate(forcing_T=Q, progress=bad_events.append, **unstable_kwargs)
        capsys.readouterr()
        true_bad = model.integrate(forcing_T=Q, progress=True, **unstable_kwargs)
        bad_err = capsys.readouterr().err
        assert "did not converge" in bad_err

        assert [e["event"] for e in bad_events] == ["start", "done"]
        assert bad_events[-1]["converged"] is False
        for candidate in (cb_bad, true_bad):
            assert candidate["info"].converged is False
            assert candidate["info"].iterations == ref_bad["info"].iterations
            for key in ("u", "v", "vor", "div", "T", "ps"):
                assert np.array_equal(candidate[key], ref_bad[key], equal_nan=True)

        # 3. Intentionally non-convergent trajectory integration: same RuntimeError for both
        with pytest.raises(RuntimeError, match="Non-finite"):
            model.integrate(forcing_T=Q, output_interval=5, progress=False, **unstable_kwargs)
        with pytest.raises(RuntimeError, match="Non-finite"):
            model.integrate(forcing_T=Q, output_interval=5, progress=True, **unstable_kwargs)
        capsys.readouterr()


def test_cli_integrate_progress_parity_normal_and_nonconvergent(
    tmp_io_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI progress modes (off/on/auto+TTY/auto+non-TTY/verbose/quiet) must have full parity."""
    with DryLBM(truncation=4, nlev=2) as model:
        Q = make_gill_heating(model.lat, model.lon, model.sigma, amplitude_k_per_day=1.0)
        forcing_nc = tmp_io_dir / "forcing_parity.nc"
        write_netcdf(forcing_nc, {"forcing_T": Q}, sigma=model.sigma, lat=model.lat, lon=model.lon)

    modes: list[tuple[str, bool, list[str]]] = [
        ("off", False, ["--progress", "off"]),
        ("on", False, ["--progress", "on"]),
        ("auto_notty", False, ["--progress", "auto"]),
        ("auto_tty", True, ["--progress", "auto"]),
        ("verbose", False, ["--verbose"]),
        ("quiet_tty", True, ["--progress", "on", "--quiet"]),
    ]

    # 1. Normal single-snapshot and trajectory runs: bit-for-bit identical NetCDF outputs
    for label, extra_args in (
        ("single", ["--scheme", "semi_implicit", "--dt", "1800", "--nsteps", "20"]),
        (
            "traj",
            [
                "--scheme",
                "semi_implicit",
                "--dt",
                "1800",
                "--nsteps",
                "12",
                "--output-interval",
                "4",
            ],
        ),
    ):
        ref_fields: dict[str, np.ndarray] | None = None
        for mode_name, is_tty, progress_flags in modes:
            monkeypatch.setattr("openlbm.cli._stderr_is_tty", lambda _t=is_tty: _t)
            out_nc = tmp_io_dir / f"parity_{label}_{mode_name}.nc"
            rc = cli_main(
                [
                    "integrate",
                    "-T",
                    "4",
                    "-L",
                    "2",
                    "--forcing",
                    str(forcing_nc),
                    "--output",
                    str(out_nc),
                    *extra_args,
                    *progress_flags,
                ]
            )
            cap = capsys.readouterr()
            assert rc == 0, f"{label}/{mode_name} failed: {cap.err}"
            assert "Integrated T4L2" in cap.out
            assert out_nc.exists()
            fields = read_netcdf(out_nc)["fields"]
            if ref_fields is None:
                ref_fields = fields
            else:
                assert fields.keys() == ref_fields.keys()
                for key, ref_arr in ref_fields.items():
                    np.testing.assert_array_equal(
                        fields[key],
                        ref_arr,
                        err_msg=f"Mismatch in {label}/{mode_name} field {key!r}",
                    )

    # 2. Intentionally non-convergent integration (single-snapshot and trajectory):
    #    ALL progress modes (including auto on TTY) must exit 2 with timestep guidance
    #    and must NOT write an output file or exit 1 with a state-validation error.
    for label, extra_args in (
        ("single_bad", ["--scheme", "rk4", "--dt", "1000000", "--nsteps", "50"]),
        (
            "traj_bad",
            ["--scheme", "rk4", "--dt", "1000000", "--nsteps", "50", "--output-interval", "10"],
        ),
    ):
        for mode_name, is_tty, progress_flags in modes:
            monkeypatch.setattr("openlbm.cli._stderr_is_tty", lambda _t=is_tty: _t)
            out_nc = tmp_io_dir / f"parity_{label}_{mode_name}.nc"
            rc = cli_main(
                [
                    "integrate",
                    "-T",
                    "4",
                    "-L",
                    "2",
                    "--forcing",
                    str(forcing_nc),
                    "--output",
                    str(out_nc),
                    *extra_args,
                    *progress_flags,
                ]
            )
            cap = capsys.readouterr()
            assert rc == 2, f"{label}/{mode_name}: expected exit 2, got {rc}; stderr={cap.err!r}"
            assert not out_nc.exists(), f"{label}/{mode_name} must not write output on failure"
            assert "Integration failed" in cap.err
            assert "non-finite" in cap.err.lower()
            assert "smaller" in cap.err.lower()
            assert "Output not written." in cap.err
            assert "openlbm: error:" not in cap.err

    # 3. Single-snapshot CLI integrate emits TTY heartbeat while native call runs
    orig_integrate = DryLBM.integrate

    def slow_integrate(self: DryLBM, *args: Any, **kwargs: Any) -> dict[str, Any]:
        time.sleep(0.08)
        return orig_integrate(self, *args, **kwargs)

    monkeypatch.setattr(DryLBM, "integrate", slow_integrate)
    monkeypatch.setattr("openlbm.cli._stderr_is_tty", lambda: True)
    monkeypatch.setattr("openlbm.cli._HEARTBEAT_INTERVAL_SEC", 0.02)
    hb_out = tmp_io_dir / "parity_single_heartbeat.nc"
    rc = cli_main(
        [
            "integrate",
            "-T",
            "4",
            "-L",
            "2",
            "--forcing",
            str(forcing_nc),
            "--output",
            str(hb_out),
            "--dt",
            "600",
            "--nsteps",
            "4",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Integrated T4L2" in cap.out
    assert "openlbm: integrating (" in cap.err
    assert "elapsed " in cap.err
    assert "openlbm: integrated 4/4 steps" in cap.err
