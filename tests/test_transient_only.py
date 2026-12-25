"""The explicit dry transient-only handle omits steady tables, not physical terms."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from conftest import make_3d_basic_state, make_gill_heating, make_zonal_basic_state
from openlbm import DryLBM, ResidualNorm, SolverType, TimeScheme, VerticalScheme, find_library
from openlbm.core import OpenLBMResidualDiagnostics, OpenLBMSolveInfo, OpenLBMSolveInfoEx, get_lib


def _without_clock(info):
    result = asdict(info)
    result.pop("elapsed_sec")
    return result


@pytest.mark.parametrize("mode", ["rest", "zonal", "3d"])
@pytest.mark.parametrize(
    "vertical_scheme", [VerticalScheme.SIMMONS_BURRIDGE, VerticalScheme.ARAKAWA_SUAREZ]
)
def test_transient_only_exact_operator_integration_and_rebind(
    mode: str, vertical_scheme: VerticalScheme
) -> None:
    with (
        DryLBM(truncation=7, nlev=5, num_threads=1, vertical_scheme=vertical_scheme) as eager,
        DryLBM(
            truncation=7,
            nlev=5,
            num_threads=1,
            vertical_scheme=vertical_scheme,
            transient_only=True,
        ) as transient,
    ):
        assert not eager.transient_only
        assert transient.transient_only
        assert transient.memory_bytes < eager.memory_bytes
        if mode != "rest":
            generator = make_zonal_basic_state if mode == "zonal" else make_3d_basic_state
            bs = generator(eager.lat, eager.lon, eager.sigma, u_jet_ms=15.0)
            for model in (eager, transient):
                model.set_basic_state(**bs, warn_subtruncation=False)
        for key, arr in eager.get_basic_state().items():
            np.testing.assert_array_equal(transient.get_basic_state()[key], arr)
        assert transient.memory_bytes < eager.memory_bytes
        forcing = make_gill_heating(eager.lat, eager.lon, eager.sigma)
        f = eager.state_grid_to_spec(T=forcing)
        np.testing.assert_array_equal(transient.state_grid_to_spec(T=forcing), f)
        x0 = f * 3600.0
        np.testing.assert_array_equal(transient.apply_operator(x0), eager.apply_operator(x0))
        for scheme in (TimeScheme.RK4, TimeScheme.SEMI_IMPLICIT):
            for nsteps in (0, 4):
                args = {"x0_spec": x0, "f_spec": f, "dt": 60.0, "nsteps": nsteps, "scheme": scheme}
                expected, expected_info = eager.integrate_spec(**args)
                actual, actual_info = transient.integrate_spec(**args)
                np.testing.assert_array_equal(actual, expected)
                assert _without_clock(actual_info) == _without_clock(expected_info)
        # The warmed apply and same-dt integration must not materialize steady tables.
        warmed_bytes = transient.memory_bytes
        for _ in range(3):
            transient.apply_operator(x0)
            transient.integrate_spec(x0_spec=x0, f_spec=f, dt=60.0, nsteps=4)
        assert transient.memory_bytes == warmed_bytes
        # Existing state modifiers preserve the handle's chosen policy.
        if mode != "rest":
            eager.truncate_basic_state()
            transient.truncate_basic_state()
            assert transient.memory_bytes < eager.memory_bytes
            np.testing.assert_array_equal(transient.apply_operator(x0), eager.apply_operator(x0))
        transient.set_basic_state_rest()
        eager.set_basic_state_rest()
        assert transient.memory_bytes < eager.memory_bytes
        np.testing.assert_array_equal(transient.apply_operator(x0), eager.apply_operator(x0))
        with pytest.raises(RuntimeError, match="transient-only"):
            transient.solve_steady_spec(f)
        with pytest.raises(RuntimeError, match="transient-only"):
            transient.solve_steady(forcing_T=forcing)


def test_transient_only_c_steady_outputs_unchanged_and_budget_does_not_build() -> None:
    with DryLBM(truncation=7, nlev=5, num_threads=1, transient_only=True) as model:
        bs = make_3d_basic_state(model.lat, model.lon, model.sigma, u_jet_ms=15.0)
        model.set_basic_state(**bs, warn_subtruncation=False)
        before = model.memory_bytes
        model._check(model._core.set_precond_max_bytes(model._handle, 1))
        assert model._core.get_precond_max_bytes(model._handle) == 1
        assert model.memory_bytes == before
        model._check(model._core.set_precond_max_bytes(model._handle, 0))
        assert model._core.get_precond_max_bytes(model._handle) == 1 << 30
        assert model.memory_bytes == before
        # Check all ABI generations directly; rejected calls cannot touch output state or info.
        fp = ctypes.POINTER(ctypes.c_double)
        f = np.zeros(model.state_size)
        x = np.full(model.state_size, 7.0)
        for solver in (SolverType.GMRES, SolverType.BICGSTAB):
            info = OpenLBMSolveInfo(iterations=12345)
            info_ex = OpenLBMSolveInfoEx(
                struct_size=ctypes.sizeof(OpenLBMSolveInfoEx), iterations=12345
            )
            expected = bytes(info)
            expected_ex = bytes(info_ex)
            args = (
                model._handle,
                f.ctypes.data_as(fp),
                x.ctypes.data_as(fp),
                1e-8,
                10,
                10,
                int(solver),
            )
            assert model._lib.openlbm_solve_steady_spec(*args, ctypes.byref(info)) != 0
            assert model._lib.openlbm_solve_steady_spec_ex(*args, ctypes.byref(info_ex)) != 0
            assert (
                model._lib.openlbm_solve_steady_spec_with_norm(
                    *args, int(ResidualNorm.ENERGY_SCALED), ctypes.byref(info_ex)
                )
                != 0
            )
            assert b"transient-only" in model._lib.openlbm_last_error(model._handle)
            assert bytes(info) == expected
            assert bytes(info_ex) == expected_ex
            np.testing.assert_array_equal(x, 7.0)
            # All grid outputs may be omitted, but the same error precedes packing.
            grid_args = (model._handle, None, None, None, None, 0, 1e-8, 10, 10, int(solver))
            outs = (None,) * 6
            diag = OpenLBMResidualDiagnostics(abs_unscaled=456.0)
            assert model._lib.openlbm_solve_steady_grid(*grid_args, *outs, ctypes.byref(info)) != 0
            assert (
                model._lib.openlbm_solve_steady_grid_ex(*grid_args, *outs, ctypes.byref(info_ex))
                != 0
            )
            assert (
                model._lib.openlbm_solve_steady_grid_with_norm(
                    *grid_args,
                    int(ResidualNorm.ENERGY_SCALED),
                    *outs,
                    ctypes.byref(info_ex),
                    ctypes.byref(diag),
                )
                != 0
            )
            assert b"transient-only" in model._lib.openlbm_last_error(model._handle)
            assert bytes(info) == expected
            assert bytes(info_ex) == expected_ex
            assert diag.abs_unscaled == 456.0


def test_transient_only_concurrent_apply_and_mixed_dt_integrations() -> None:
    with DryLBM(truncation=7, nlev=5, num_threads=1, transient_only=True) as model:
        model.set_basic_state(
            **make_3d_basic_state(model.lat, model.lon, model.sigma), warn_subtruncation=False
        )
        rng = np.random.default_rng(825)
        x0 = rng.standard_normal(model.state_size) * 1e-6
        f = rng.standard_normal(model.state_size) * 1e-8
        dts = (60.0, 120.0, 240.0, 480.0)
        y_ref = model.apply_operator(x0)
        refs = [model.integrate_spec(x0_spec=x0, f_spec=f, dt=dt, nsteps=3)[0] for dt in dts]

        def worker(i: int) -> None:
            for _ in range(4):
                np.testing.assert_array_equal(model.apply_operator(x0), y_ref)
                y, info = model.integrate_spec(x0_spec=x0, f_spec=f, dt=dts[i], nsteps=3)
                assert info.converged
                np.testing.assert_array_equal(y, refs[i])
                assert model.memory_bytes > 0

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, i) for i in range(4)]
            for future in futures:
                future.result()


def test_transient_only_requires_native_symbol(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_lib(), "has_create_v2_transient", False)
    with pytest.raises(NotImplementedError, match="openlbm_create_v2_transient"):
        DryLBM(truncation=3, nlev=2, transient_only=True)
    with DryLBM(truncation=3, nlev=2) as regular:
        assert not regular.transient_only


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ELF C++ allocation interposition")
def test_transient_only_native_allocation_failure_rolls_back(tmp_path: Path) -> None:
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler {cxx} unavailable")
    repo = Path(__file__).resolve().parent.parent
    lib_path = find_library().resolve()
    source = tmp_path / "transient_oom.cpp"
    binary = tmp_path / "transient_oom"
    source.write_text(
        r"""
#include "openlbm/c_api.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <new>
#include <vector>

namespace {
std::atomic<int> fail_after{-1};
std::atomic<bool> triggered{false};
void maybe_fail() {
    int cur = fail_after.load();
    while (cur >= 0) {
        if (fail_after.compare_exchange_weak(cur, cur - 1)) {
            if (cur == 0) {
                triggered.store(true);
                throw std::bad_alloc();
            }
            break;
        }
    }
}
}
void* operator new(std::size_t bytes) {
    maybe_fail();
    void* p = std::malloc(bytes ? bytes : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
    maybe_fail();
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(alignment), bytes ? bytes : 1) != 0) {
        throw std::bad_alloc();
    }
    return p;
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
    return ::operator new(bytes, alignment);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

int main() {
    OpenLBMConfigV2 cfg{};
    assert(openlbm_default_config_v2(&cfg, sizeof(cfg), 7, 5) == 0);
    cfg.num_threads = 1;
    fail_after.store(0);
    assert(openlbm_create_v2_transient(&cfg) == nullptr);
    fail_after.store(-1);
    assert(triggered.load());
    OpenLBMHandle* h = openlbm_create_v2_transient(&cfg);
    assert(h);
    const auto ny = static_cast<std::size_t>(openlbm_get_nlat(h));
    const auto nx = static_cast<std::size_t>(openlbm_get_nlon(h));
    const auto k = static_cast<std::size_t>(openlbm_get_nlev(h));
    const auto n = static_cast<std::size_t>(openlbm_get_state_size(h));
    std::vector<double> u(k*ny*nx), v(u.size()), t(u.size()), ps(ny*nx);
    assert(openlbm_get_basic_state_grid(h, u.data(), v.data(), t.data(), ps.data()) == 0);
    for (std::size_t i = 0; i < u.size(); ++i) u[i] = 5.0 * std::sin(0.01 * static_cast<double>(i));
    assert(openlbm_set_basic_state_grid_ex(h, u.data(), v.data(), t.data(), ps.data(), 0) == 0);
    std::vector<double> x(n), reference(n), result(n), changed_u(u), read_u(u.size());
    for (std::size_t i = 0; i < n; ++i) x[i] = 1e-6 * std::sin(0.07 * static_cast<double>(i));
    assert(openlbm_apply_operator(h, x.data(), reference.data()) == 0);
    for (double& ui : changed_u) ui += 1.0;
    int failures = 0;
    int late_failures = 0;
    for (int ordinal : {0, 1, 5, 15, 25, 40, 60, 90}) {
        triggered.store(false);
        fail_after.store(ordinal);
        const int rc = openlbm_set_basic_state_grid_ex(h, changed_u.data(), v.data(), t.data(), ps.data(), 0);
        fail_after.store(-1);
        if (rc != 0) {
            assert(triggered.load());
            ++failures;
            if (ordinal >= 15) ++late_failures;
            assert(openlbm_get_basic_state_grid(h, read_u.data(), nullptr, nullptr, nullptr) == 0);
            assert(read_u == u);
            assert(openlbm_apply_operator(h, x.data(), result.data()) == 0);
            assert(result == reference);
        } else {
            // An ordinal beyond the allocation count (or a recoverable allocation)
            // can succeed. Restore the original state before the next attempt.
            assert(openlbm_set_basic_state_grid_ex(h, u.data(), v.data(), t.data(), ps.data(), 0) == 0);
            assert(openlbm_apply_operator(h, x.data(), result.data()) == 0);
            assert(result == reference);
        }
    }
    assert(failures >= 3 && late_failures >= 1);
    std::vector<double> f(n, 0.0), out(n, 7.0);
    OpenLBMSolveInfo info{};
    info.iterations = 12345;
    assert(openlbm_solve_steady_spec(h, f.data(), out.data(), 1e-8, 20, 20, OPENLBM_SOLVER_GMRES, &info) != 0);
    for (double vout : out) assert(vout == 7.0);
    assert(info.iterations == 12345);
    openlbm_destroy(h);
    return 0;
}
""",
        encoding="utf-8",
    )
    cmd = [
        cxx,
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fopenmp",
        f"-I{repo / 'cpp' / 'include'}",
        str(source),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(binary),
    ]
    build = subprocess.run(cmd, check=False, text=True, capture_output=True)
    assert build.returncode == 0, build.stdout + build.stderr
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    run = subprocess.run(
        [str(binary)], check=False, text=True, capture_output=True, env=env, timeout=30
    )
    assert run.returncode == 0, run.stdout + run.stderr
