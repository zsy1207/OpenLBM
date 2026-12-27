"""Multi-threaded concurrency regression tests on a shared DryLBM handle."""

from __future__ import annotations

import concurrent.futures
import ctypes
import os
import pathlib
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable

import numpy as np
import pytest
from conftest import run_rlimit_as_subprocess
from openlbm import DryLBM, SolverType, TimeScheme
from openlbm.core import OpenLBMSolveInfo, find_library, get_lib


def _call_c_integrate_spec_invalid_dt(m: DryLBM, dt: float) -> str:
    """Invoke C openlbm_integrate_spec directly with invalid dt to populate openlbm_last_error."""
    null_dbl = ctypes.POINTER(ctypes.c_double)()
    x_out = np.empty(m.state_size, dtype=np.float64)
    c_info = OpenLBMSolveInfo()
    rc = m._lib.openlbm_integrate_spec(
        m._handle,
        null_dbl,
        null_dbl,
        dt,
        1,
        int(TimeScheme.SEMI_IMPLICIT),
        x_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(c_info),
    )
    assert rc != 0
    err = m._lib.openlbm_last_error(m._handle).decode("utf-8")
    assert "dt" in err and "> 0" in err
    return err


def _make_jet_u(model: DryLBM, amp: float = 25.0) -> np.ndarray:
    u_bs = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
    for k in range(model.nlev):
        u_bs[k, :, :] = (amp * np.sin(np.pi * model.sigma[k])) * (
            np.cos(np.deg2rad(model.lat))[:, None] ** 2
        )
    return u_bs


def test_concurrent_apply_operator_and_integrate_spec() -> None:
    """Concurrent apply_operator and SEMI_IMPLICIT integrate_spec with distinct dt values."""
    rng = np.random.default_rng(42)
    n_workers = 4
    n_iters = 8

    with DryLBM(truncation=21, nlev=5, num_threads=1) as model:
        model.set_basic_state(u=_make_jet_u(model))

        xs = [rng.standard_normal(model.state_size) for _ in range(n_workers)]
        fs = [rng.standard_normal(model.state_size) * 1e-6 for _ in range(n_workers)]
        dts = [600.0, 900.0, 1200.0, 1800.0]

        refs = [model.apply_operator(x) for x in xs]
        irefs = [
            model.integrate_spec(
                f_spec=fs[i], dt=dts[i], nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT
            )[0]
            for i in range(n_workers)
        ]

        def worker(i: int) -> None:
            ref_norm = max(float(np.linalg.norm(refs[i])), 1e-30)
            iref_norm = max(float(np.linalg.norm(irefs[i])), 1e-30)
            for _ in range(n_iters):
                y = model.apply_operator(xs[i])
                assert np.all(np.isfinite(y))
                rel_op = float(np.linalg.norm(y - refs[i])) / ref_norm
                assert rel_op < 1e-12, f"worker {i} apply_operator rel_err={rel_op}"

                x_out, info = model.integrate_spec(
                    f_spec=fs[i], dt=dts[i], nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT
                )
                assert info.converged
                assert np.all(np.isfinite(x_out))
                rel_int = float(np.linalg.norm(x_out - irefs[i])) / iref_norm
                assert rel_int < 1e-12, f"worker {i} integrate_spec rel_err={rel_int}"

                assert model.memory_bytes > 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(worker, i) for i in range(n_workers)]
            for fut in futures:
                fut.result()


def test_concurrent_steady_solve_and_spectral_transforms() -> None:
    """Concurrent GMRES steady solves and 3D spectral transforms share one handle safely."""
    rng = np.random.default_rng(123)
    n_workers = 4

    with DryLBM(truncation=15, nlev=4, pi_damping=1e-6, num_threads=1) as model:
        model.set_basic_state(u=_make_jet_u(model, amp=15.0))

        fs = [rng.standard_normal(model.state_size) * 1e-6 for _ in range(n_workers)]
        grids = [
            rng.standard_normal((model.nlev, model.nlat, model.nlon)) for _ in range(n_workers)
        ]

        steady_refs = [
            model.solve_steady_spec(
                fs[i], tol=1e-8, max_iter=300, restart=30, solver=SolverType.GMRES
            )[0]
            for i in range(n_workers)
        ]
        spec_refs = [model.grid_to_spec_3d(grids[i]) for i in range(n_workers)]
        grid_refs = [model.spec_to_grid_3d(spec_refs[i]) for i in range(n_workers)]

        def worker(i: int) -> None:
            sref_norm = max(float(np.linalg.norm(steady_refs[i])), 1e-30)
            sp_norm = max(float(np.linalg.norm(spec_refs[i])), 1e-30)
            gr_norm = max(float(np.linalg.norm(grid_refs[i])), 1e-30)

            for _ in range(3):
                sp = model.grid_to_spec_3d(grids[i])
                assert float(np.linalg.norm(sp - spec_refs[i])) / sp_norm < 1e-12
                gr = model.spec_to_grid_3d(sp)
                assert float(np.linalg.norm(gr - grid_refs[i])) / gr_norm < 1e-12

            x_sol, info = model.solve_steady_spec(
                fs[i], tol=1e-8, max_iter=300, restart=30, solver=SolverType.GMRES
            )
            assert info.converged
            assert np.all(np.isfinite(x_sol))
            rel_err = float(np.linalg.norm(x_sol - steady_refs[i])) / sref_norm
            assert rel_err < 1e-12, f"worker {i} steady_solve rel_err={rel_err}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(worker, i) for i in range(n_workers)]
            for fut in futures:
                fut.result()


def test_concurrent_error_state_isolation() -> None:
    """Thread-local error reporting isolates errors from concurrent successful calls."""
    rng = np.random.default_rng(7)

    with DryLBM(truncation=15, nlev=4, num_threads=1) as model:
        model.set_basic_state(u=_make_jet_u(model, amp=10.0))
        x = rng.standard_normal(model.state_size)
        ref = model.apply_operator(x)
        ref_norm = max(float(np.linalg.norm(ref)), 1e-30)

        def error_worker() -> None:
            for _ in range(30):
                _call_c_integrate_spec_invalid_dt(model, -10.0)
                # Direct C API null-pointer error check on this thread
                null_dbl = ctypes.POINTER(ctypes.c_double)()
                rc = model._lib.openlbm_apply_operator(model._handle, null_dbl, null_dbl)
                assert rc != 0
                err = model._lib.openlbm_last_error(model._handle).decode("utf-8")
                assert "null pointer" in err

        def ok_worker() -> None:
            for _ in range(30):
                y = model.apply_operator(x)
                assert float(np.linalg.norm(y - ref)) / ref_norm < 1e-12

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futs = [
                executor.submit(error_worker),
                executor.submit(ok_worker),
                executor.submit(ok_worker),
                executor.submit(error_worker),
            ]
            for fut in futs:
                fut.result()


def test_per_handle_error_isolation_single_thread() -> None:
    """Two live handles on one thread keep independent openlbm_last_error state."""
    rng = np.random.default_rng(17)

    with (
        DryLBM(truncation=15, nlev=4, num_threads=1) as model_a,
        DryLBM(truncation=15, nlev=4, num_threads=1) as model_b,
    ):
        x_a = rng.standard_normal(model_a.state_size)
        x_b = rng.standard_normal(model_b.state_size)

        def last_err(m: DryLBM) -> str:
            return m._lib.openlbm_last_error(m._handle).decode("utf-8")

        assert last_err(model_a) == ""
        assert last_err(model_b) == ""

        # Rejected integration on A must not leak to B
        err_a = _call_c_integrate_spec_invalid_dt(model_a, -10.0)
        assert "dt" in err_a
        assert last_err(model_b) == ""

        # Successful apply_operator on B must not clear A's error
        y_b = model_b.apply_operator(x_b)
        assert np.all(np.isfinite(y_b))
        assert last_err(model_a) == err_a
        assert last_err(model_b) == ""

        # Distinct error on B must leave A's error intact
        null_dbl = ctypes.POINTER(ctypes.c_double)()
        rc = model_b._lib.openlbm_apply_operator(model_b._handle, null_dbl, null_dbl)
        assert rc != 0
        err_b = last_err(model_b)
        assert "null pointer" in err_b
        assert last_err(model_a) == err_a

        # Successful apply_operator on A clears A's error without affecting B's error
        y_a = model_a.apply_operator(x_a)
        assert np.all(np.isfinite(y_a))
        assert last_err(model_a) == ""
        assert last_err(model_b) == err_b


@pytest.mark.skipif(
    sys.platform != "linux", reason="C++ operator new interposition test requires Linux"
)
def test_two_handle_error_isolation_under_bookkeeping_alloc_failure(
    tmp_path: pathlib.Path,
) -> None:
    """Two tiny handles keep independent last_error when error bookkeeping cannot allocate."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler required for operator-new fault injection test")

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    include_dir = repo_root / "cpp" / "include"
    lib_path = find_library().resolve()

    cpp_src = tmp_path / "test_err_oom.cpp"
    exe_path = tmp_path / "test_err_oom"
    cpp_src.write_text(
        r"""
#include "openlbm/c_api.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {
std::atomic<bool> g_fail_alloc{false};
std::atomic<int> g_alloc_failures{0};
}  // namespace

void* operator new(std::size_t sz) {
    if (g_fail_alloc.load(std::memory_order_acquire)) {
        g_alloc_failures.fetch_add(1, std::memory_order_relaxed);
        throw std::bad_alloc();
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void operator delete[](void* p) noexcept {
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

static bool require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        return false;
    }
    return true;
}

int main() {
    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 5, 3);
    cfg.num_threads = 1;

    OpenLBMHandle* a = openlbm_create(&cfg);
    OpenLBMHandle* b = openlbm_create(&cfg);
    if (!require(a != nullptr && b != nullptr, "create handles A and B")) {
        openlbm_destroy(a);
        openlbm_destroy(b);
        return 1;
    }

    // Inject allocation failure ONLY during error bookkeeping.
    // Check each openlbm_last_error() snapshot before the next openlbm_last_error()
    // call on the same thread (per the documented snapshot lifetime).
    std::vector<double> out_b(static_cast<std::size_t>(openlbm_get_state_size(b)), 0.0);
    g_fail_alloc.store(true, std::memory_order_release);

    const int rc_a = openlbm_apply_operator(a, nullptr, nullptr);
    const bool a_1_ok = (std::strcmp(openlbm_last_error(a), "null pointer") == 0);
    const bool b_1_ok = (std::strcmp(openlbm_last_error(b), "") == 0);

    // Trigger a distinct fallback error on B ("std::bad_alloc" from integrate_spec
    // invalid_argument construction under OOM) to prove A's error is not overwritten.
    const int rc_b = openlbm_integrate_spec(b, nullptr, nullptr, -1.0, 1, 0, out_b.data(), nullptr);
    const bool a_2_ok = (std::strcmp(openlbm_last_error(a), "null pointer") == 0);
    const bool b_2_ok = (std::strstr(openlbm_last_error(b), "bad_alloc") != nullptr);

    // Clear A without allocating; B must remain intact.
    const int rc_clear_a = openlbm_get_grid(a, nullptr, nullptr, nullptr, nullptr);
    const bool a_3_ok = (std::strcmp(openlbm_last_error(a), "") == 0);
    const bool b_3_ok = (std::strstr(openlbm_last_error(b), "bad_alloc") != nullptr);

    // Re-trigger error on A on the main thread, then verify a second thread
    // recording an allocation-free fallback error on A is isolated per caller.
    const int rc_a_again = openlbm_apply_operator(a, nullptr, nullptr);

    g_fail_alloc.store(false, std::memory_order_release);
    bool worker_ok = false;
    std::thread worker([&]() {
        g_fail_alloc.store(true, std::memory_order_release);
        const int w_rc = openlbm_integrate_spec(a, nullptr, nullptr, 1.0, 1, 0, nullptr, nullptr);
        const char* w_err = openlbm_last_error(a);
        const bool w_err_ok = (std::strcmp(w_err, "null pointer") == 0);
        const int w_clr = openlbm_get_grid(a, nullptr, nullptr, nullptr, nullptr);
        const char* w_err_after = openlbm_last_error(a);
        worker_ok = (w_rc == -1)
            && w_err_ok
            && (w_clr == 0)
            && (std::strcmp(w_err_after, "") == 0);
        g_fail_alloc.store(false, std::memory_order_release);
    });
    worker.join();

    const char* err_a_after_worker = openlbm_last_error(a);
    const int failures = g_alloc_failures.load(std::memory_order_relaxed);

    bool ok = true;
    ok &= require(failures > 0, "allocation failure was actually injected");
    ok &= require(rc_a == -1, "apply_operator(A, null, null) returns -1");
    ok &= require(a_1_ok, "after A, last_error(A) == 'null pointer'");
    ok &= require(b_1_ok, "after A, last_error(B) == ''");
    ok &= require(rc_b == -1, "integrate_spec(B, dt=-1) returns -1");
    ok &= require(a_2_ok, "after B, last_error(A) retains 'null pointer'");
    ok &= require(b_2_ok, "after B, last_error(B) reports distinct error ('bad_alloc')");
    ok &= require(rc_clear_a == 0, "openlbm_get_grid(A) succeeds");
    ok &= require(a_3_ok, "after clearing A, last_error(A) == ''");
    ok &= require(b_3_ok, "after clearing A, last_error(B) retains its error");
    ok &= require(rc_a_again == -1, "second apply_operator(A, null, null) returns -1");
    ok &= require(worker_ok, "worker thread fallback error is isolated on handle A");
    ok &= require(std::strcmp(err_a_after_worker, "null pointer") == 0, "clearing A on worker preserves main thread's error on A");

    openlbm_destroy(a);
    openlbm_destroy(b);
    return ok ? 0 : 1;
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        f"-I{include_dir}",
        str(cpp_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-pthread",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"

    env = os.environ.copy()
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, env=env, check=False)
    assert run.returncode == 0, (
        f"Two-handle OOM fallback regression failed (rc={run.returncode})\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


@pytest.mark.skipif(
    sys.platform != "linux", reason="C++ operator new interposition test requires Linux"
)
def test_fallback_error_snapshot_lifetime_under_slot_pressure(tmp_path: pathlib.Path) -> None:
    """Returned openlbm_last_error() pointer stays stable under >16-thread fallback slot eviction."""
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("No C++ compiler found on PATH")

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    include_dir = repo_root / "cpp" / "include"
    lib_path = find_library().resolve()

    cpp_src = tmp_path / "fallback_snapshot_pressure_test.cpp"
    exe_path = tmp_path / "fallback_snapshot_pressure_test"
    cpp_src.write_text(
        r"""
#include "openlbm/c_api.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <thread>
#include <vector>

namespace {
thread_local bool t_fail_alloc = false;
std::atomic<int> g_alloc_failures{0};
}  // namespace

void* operator new(std::size_t sz) {
    if (t_fail_alloc) {
        g_alloc_failures.fetch_add(1, std::memory_order_relaxed);
        throw std::bad_alloc();
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void operator delete[](void* p) noexcept {
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

static bool require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        return false;
    }
    return true;
}

int main() {
    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 5, 3);
    cfg.num_threads = 1;

    OpenLBMHandle* h = openlbm_create(&cfg);
    if (!require(h != nullptr, "create handle")) {
        return 1;
    }
    const int state_size = openlbm_get_state_size(h);

    // 1. Owner thread records a fallback error ("null pointer") and obtains a snapshot.
    t_fail_alloc = true;
    const int rc_owner = openlbm_apply_operator(h, nullptr, nullptr);
    const char* owner_snap = openlbm_last_error(h);
    t_fail_alloc = false;

    bool ok = true;
    ok &= require(rc_owner == -1, "owner apply_operator(null, null) fails");
    ok &= require(std::strcmp(owner_snap, "null pointer") == 0, "initial owner snapshot == 'null pointer'");

    // 2. Spawn 24 (> 16 kFallbackSlots) worker threads that concurrently trigger a DIFFERENT
    //    fallback error ("std::bad_alloc") on the same handle, evicting and overwriting all
    //    16 fallback slots (including the owner's slot) while the owner keeps reading owner_snap.
    constexpr int kWorkers = 24;
    std::vector<std::vector<double>> worker_outs(
        kWorkers, std::vector<double>(static_cast<std::size_t>(state_size), 0.0)
    );
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> workers_done{0};
    std::atomic<int> worker_failures{0};
    std::atomic<int> workers_with_snap{0};

    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int i = 0; i < kWorkers; ++i) {
        threads.emplace_back([&, i]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            t_fail_alloc = true;
            const int rc = openlbm_integrate_spec(
                h, nullptr, nullptr, -1.0, 1, 0, worker_outs[static_cast<std::size_t>(i)].data(), nullptr
            );
            const char* w_snap = openlbm_last_error(h);
            // Under 24-thread contention on 16 fallback slots, a worker's slot may already
            // be evicted before it calls openlbm_last_error(h) (returning ""). When non-empty,
            // it must contain "bad_alloc" and remain stable across subsequent slot evictions.
            const bool w_non_empty = (w_snap[0] != '\0');
            const bool w_ok = (rc == -1) && (!w_non_empty || std::strstr(w_snap, "bad_alloc") != nullptr);
            char expected[256] = {};
            if (w_non_empty) {
                std::strncpy(expected, w_snap, sizeof(expected) - 1);
                workers_with_snap.fetch_add(1, std::memory_order_relaxed);
            }
            // Re-read w_snap after a brief yield while sibling workers continue evicting slots.
            std::this_thread::yield();
            const bool w_stable = !w_non_empty || (std::strcmp(w_snap, expected) == 0);
            t_fail_alloc = false;
            if (!w_ok || !w_stable) {
                worker_failures.fetch_add(1, std::memory_order_relaxed);
            }
            workers_done.fetch_add(1, std::memory_order_release);
        });
    }

    while (ready.load(std::memory_order_acquire) < kWorkers) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);

    // Owner continuously reads its previously returned pointer while workers evict all slots.
    bool snap_intact_during_eviction = true;
    while (workers_done.load(std::memory_order_acquire) < kWorkers) {
        if (std::strcmp(owner_snap, "null pointer") != 0) {
            snap_intact_during_eviction = false;
        }
    }
    for (auto& t : threads) {
        t.join();
    }

    // 3. Even after all 24 workers have finished and evicted the owner's fallback slot,
    //    the previously returned owner_snap must remain unchanged until the next
    //    openlbm_last_error() call on the owner thread.
    ok &= require(g_alloc_failures.load(std::memory_order_relaxed) > kWorkers, "fallback allocations were injected");
    ok &= require(worker_failures.load(std::memory_order_relaxed) == 0, "all workers saw stable fallback snapshots");
    ok &= require(workers_with_snap.load(std::memory_order_relaxed) >= 1, "at least one worker captured a non-empty fallback snapshot");
    ok &= require(snap_intact_during_eviction, "owner_snap stayed 'null pointer' during concurrent slot eviction");
    ok &= require(std::strcmp(owner_snap, "null pointer") == 0, "owner_snap still == 'null pointer' after eviction");

    // 4. Calling openlbm_last_error(h) again on the owner thread confirms its slot was
    //    indeed evicted from ErrorTable::fallback_slots under >16-thread pressure.
    const char* after_eviction = openlbm_last_error(h);
    ok &= require(std::strcmp(after_eviction, "") == 0, "re-querying after >16-thread eviction returns ''");

    openlbm_destroy(h);
    return ok ? 0 : 1;
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        f"-I{include_dir}",
        str(cpp_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-pthread",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"

    env = os.environ.copy()
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, env=env, check=False)
    assert run.returncode == 0, (
        f"Fallback snapshot slot-pressure test failed (rc={run.returncode})\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


def test_cross_thread_handle_destruction_and_worker_reuse() -> None:
    """Destroying handles on the owner thread releases worker errors cleanly."""
    rng = np.random.default_rng(23)

    def last_err(m: DryLBM) -> str:
        return m._lib.openlbm_last_error(m._handle).decode("utf-8")

    # 1. Owner thread creates four tiny models; one long-lived worker records errors
    #    on all four; owner destroys all four; worker is then reused on a new model.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker_pool:
        models = [DryLBM(truncation=5, nlev=3, num_threads=1) for _ in range(4)]

        def trigger_errors(handles: list[DryLBM]) -> list[str]:
            msgs: list[str] = []
            null_dbl = ctypes.POINTER(ctypes.c_double)()
            for idx, m in enumerate(handles):
                if idx % 2 == 0:
                    _call_c_integrate_spec_invalid_dt(m, -10.0)
                else:
                    rc = m._lib.openlbm_apply_operator(m._handle, null_dbl, null_dbl)
                    assert rc != 0
                msgs.append(last_err(m))
            return msgs

        worker_msgs = worker_pool.submit(trigger_errors, models).result()
        assert len(worker_msgs) == 4
        assert all(msg != "" for msg in worker_msgs)

        # Owner thread saw no errors on its own thread
        for m in models:
            assert last_err(m) == ""

        # Destroy all four handles on the owner thread (different from the worker)
        for m in models:
            m.close()

        # Reuse the same long-lived worker on a fresh handle
        with DryLBM(truncation=5, nlev=3, num_threads=1) as fresh:
            x = rng.standard_normal(fresh.state_size)

            def reuse_worker() -> None:
                assert last_err(fresh) == ""
                _call_c_integrate_spec_invalid_dt(fresh, -5.0)
                assert "dt" in last_err(fresh)
                y = fresh.apply_operator(x)
                assert np.all(np.isfinite(y))
                assert last_err(fresh) == ""

            worker_pool.submit(reuse_worker).result()

    # 2. Short-lived worker threads error on a long-lived handle and exit before
    #    the owner thread continues using and destroying the handle.
    with DryLBM(truncation=5, nlev=3, num_threads=1) as shared:
        x = rng.standard_normal(shared.state_size)

        def short_lived_error() -> None:
            _call_c_integrate_spec_invalid_dt(shared, -1.0)
            assert "dt" in last_err(shared)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as temp_pool:
            for fut in [temp_pool.submit(short_lived_error) for _ in range(4)]:
                fut.result()

        assert last_err(shared) == ""
        y = shared.apply_operator(x)
        assert np.all(np.isfinite(y))
        assert last_err(shared) == ""


def test_set_basic_state_invalidates_imex_cache() -> None:
    """Updating basic state clears cached IMEX LU factorizations cleanly."""
    rng = np.random.default_rng(99)

    with (
        DryLBM(truncation=15, nlev=4, num_threads=1) as model,
        DryLBM(truncation=15, nlev=4, num_threads=1) as fresh,
    ):
        f = rng.standard_normal(model.state_size) * 1e-6
        dts = [600.0, 1200.0, 1800.0, 2400.0]

        # Populate IMEX cache on initial basic state
        model.set_basic_state(u=_make_jet_u(model, amp=15.0))
        for dt in dts:
            model.integrate_spec(f_spec=f, dt=dt, nsteps=2, scheme=TimeScheme.SEMI_IMPLICIT)

        # Switch to a different temperature profile & jet basic state
        T_new = np.full((model.nlev, model.nlat, model.nlon), 260.0, dtype=np.float64)
        for k in range(model.nlev):
            T_new[k, :, :] = 220.0 + 70.0 * model.sigma[k]
        u_new = _make_jet_u(model, amp=30.0)
        model.set_basic_state(u=u_new, T=T_new)
        fresh.set_basic_state(u=u_new, T=T_new)

        refs = [
            fresh.integrate_spec(f_spec=f, dt=dt, nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT)[0]
            for dt in dts
        ]

        def worker(i: int) -> None:
            out, _ = model.integrate_spec(
                f_spec=f, dt=dts[i], nsteps=3, scheme=TimeScheme.SEMI_IMPLICIT
            )
            rel = float(np.linalg.norm(out - refs[i])) / max(float(np.linalg.norm(refs[i])), 1e-30)
            assert rel < 1e-12

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            for fut in [executor.submit(worker, i) for i in range(4)]:
                fut.result()


def test_apply_workspace_allocation_failure_and_retry() -> None:
    """Concurrent leased ApplyScratch std::bad_alloc recovers cleanly with exact memory accounting."""
    script = r"""
import concurrent.futures
import ctypes
import resource
import threading
import numpy as np
from openlbm import DryLBM


def make_jet(model: DryLBM, amp: float = 20.0) -> np.ndarray:
    u_bs = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
    for k in range(model.nlev):
        u_bs[k, :, :] = (amp * np.sin(np.pi * model.sigma[k])) * (
            np.cos(np.deg2rad(model.lat))[:, None] ** 2
        )
    return u_bs


rng = np.random.default_rng(314)

with DryLBM(truncation=5, nlev=32, nlat=128, nlon=256, num_threads=1) as large_a, \
     DryLBM(truncation=5, nlev=32, nlat=128, nlon=256, num_threads=1) as large_b:
    u_large = make_jet(large_a)
    large_a.set_basic_state(u=u_large)
    large_b.set_basic_state(u=u_large)
    x_large = np.ascontiguousarray(rng.standard_normal(large_a.state_size), dtype=np.float64)
    y_ref = large_a.apply_operator(x_large)
    assert np.all(np.isfinite(y_ref))
    mem_before = large_a.memory_bytes

    y_tmp1 = np.empty(large_a.state_size, dtype=np.float64)
    y_tmp2 = np.empty(large_a.state_size, dtype=np.float64)
    x_ptr = x_large.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    y1_ptr = y_tmp1.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    y2_ptr = y_tmp2.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    # Each leased ApplyScratch is ~48 MiB (6 padded 3D buffers of 32*128*256*8 B;
    # Fu/u_p, Fv/v_p, KE_p/vor_p, T_src/div_p, and T_flux_x/T_p are aliased in place).
    # Single-threaded apply reuses the 1 pre-allocated pooled scratch (zero-alloc).
    # Two concurrent callers force a second ApplyScratch allocation which fails under +12 MiB.
    barrier = threading.Barrier(2)

    def caller(y_ptr, reps: int) -> list[tuple[int, str]]:
        barrier.wait()
        out = []
        for _ in range(reps):
            rc = large_a._lib.openlbm_apply_operator(large_a._handle, x_ptr, y_ptr)
            err = large_a._lib.openlbm_last_error(large_a._handle).decode("utf-8")
            out.append((rc, err))
        return out

    # Pre-create the worker pool before capping RLIMIT_AS so thread stack mmap succeeds.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        # Warm both worker threads concurrently so both OS threads exist before RLIMIT_AS.
        warm_barrier = threading.Barrier(2, timeout=5.0)
        f_warm = [pool.submit(warm_barrier.wait) for _ in range(2)]
        for f in f_warm:
            f.result()

        soft_orig, hard_orig = _apply_rlimit_as(12 * 1024 * 1024)
        try:
            f1 = pool.submit(caller, y1_ptr, 6)
            f2 = pool.submit(caller, y2_ptr, 6)
            res = f1.result() + f2.result()
        finally:
            resource.setrlimit(resource.RLIMIT_AS, (soft_orig, hard_orig))

    failed = [(rc, err) for rc, err in res if rc != 0]
    assert len(failed) > 0, "expected concurrent lease overflow std::bad_alloc under capped RLIMIT_AS"
    assert all("bad_alloc" in err for _, err in failed), f"unexpected errors: {failed}"

    # Pool and memory accounting remain intact after failed lease allocation.
    assert large_a.memory_bytes == mem_before

    # Retry on the SAME handle and on a DIFFERENT handle of the same shape.
    y_same = large_a.apply_operator(x_large)
    y_diff = large_b.apply_operator(x_large)
    assert np.all(np.isfinite(y_same))
    assert np.all(np.isfinite(y_diff))
    ref_norm = max(float(np.linalg.norm(y_ref)), 1e-30)
    assert float(np.linalg.norm(y_same - y_ref)) / ref_norm < 1e-12
    assert float(np.linalg.norm(y_diff - y_ref)) / ref_norm < 1e-12
"""
    run_rlimit_as_subprocess(
        script,
        env_overrides={
            "OMP_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "1",
            "MALLOC_MMAP_THRESHOLD_": "131072",
        },
        failure_context="ApplyScratch retry subprocess failed",
    )


def test_padded_basic_state_cache_and_leased_scratch_accounting() -> None:
    """Immutable padded basic-state cache and leased scratch pool preserve #40 accounting and #8 safety."""
    rng = np.random.default_rng(408)
    with (
        DryLBM(truncation=21, nlev=10, num_threads=1) as reused,
        DryLBM(truncation=21, nlev=10, num_threads=1) as fresh,
    ):
        ngrid2d = len(reused.lat) * len(reused.lon)
        assert (ngrid2d * 8) % 4096 == 0
        level_stride = ngrid2d + 8

        u1 = _make_jet_u(reused, amp=15.0)
        u2 = _make_jet_u(reused, amp=28.0)
        x = rng.standard_normal(reused.state_size) * 1e-5

        reused.set_basic_state_rest()
        mem_rest = reused.memory_bytes
        _ = reused.apply_operator(x)

        reused.set_basic_state(u=u1)
        mem_non_rest = reused.memory_bytes
        # Owned C API handle layout after releasing duplicate unpadded 3D BasicState buffers:
        # - BasicState retains only 4 2D buffers (ps, pi, dpi_dx, dpi_dy) = 4 * ngrid2d * 8.
        # - LinearOperator allocates 7 cached 3D basic-state buffers (6*K + (K+1); bs_T_anom omitted)
        #   + 6 pooled 3D scratch buffers (Fu/u_p, Fv/v_p, KE_p/vor_p, T_src/div_p, and
        #   T_flux_x/T_p aliased in place) = (13K+1) * level_stride * 8.
        # Subtract retained BasicState 2D allocations so they cannot mask workspace accounting.
        bs_non_rest_bytes = 4 * ngrid2d * 8
        min_ws_3d_bytes = (13 * reused.nlev + 1) * level_stride * 8
        assert (mem_non_rest - mem_rest) - bs_non_rest_bytes >= min_ws_3d_bytes

        # Separately verify lazy non-resting preconditioner warm growth on first steady solve.
        _ = reused.solve_steady_spec(x, max_iter=1)
        mem_non_rest_warm = reused.memory_bytes
        assert mem_non_rest_warm > mem_non_rest

        out_bs1 = reused.apply_operator(x)
        # Switching back to resting state must release all 3D basic-state, cache, and scratch buffers.
        reused.set_basic_state_rest()
        assert reused.memory_bytes == mem_rest
        _ = reused.apply_operator(x)
        reused.set_basic_state(u=u2)
        out_reused = reused.apply_operator(x)

        fresh.set_basic_state(u=u2)
        out_fresh = fresh.apply_operator(x)
        assert not np.array_equal(out_bs1, out_reused)
        assert np.array_equal(out_reused, out_fresh)
        assert reused.memory_bytes == fresh.memory_bytes

        # Concurrent const apply() leases exclusive padded scratch buffers safely.
        # The constructor sets the creator task's OpenMP ICV, not every Python
        # worker's ICV. Keep the existing creator reference and also capture a
        # serialized reference on each actual worker, before concurrent calls.
        n_workers = 4
        xs = [rng.standard_normal(reused.state_size) * 1e-5 for _ in range(n_workers)]
        refs = [reused.apply_operator(xi) for xi in xs]
        peak_bytes = mem_non_rest

        # Query only the OpenMP runtime already linked to the native library.
        # Some loaders do not expose dependency symbols. The ICV is a requested
        # upper bound, not a measurement of a team inside a native kernel.
        omp_queries = {}
        lib = get_lib().lib
        for name in ("omp_get_max_threads", "omp_get_thread_limit", "omp_get_dynamic"):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = []
                fn.restype = ctypes.c_int
                omp_queries[name] = fn

        def omp_icv() -> dict[str, int]:
            return {name: int(fn()) for name, fn in omp_queries.items()}

        creator_icv = omp_icv()
        print(
            f"creator OpenMP ICV={creator_icv or 'unavailable'}; kernel team not exported",
            flush=True,
        )

        block_size = reused.nlev * reused.nmodes
        field_slices = {
            "all": slice(None),
            "vor": slice(0, block_size),
            "div": slice(block_size, 2 * block_size),
            "T": slice(2 * block_size, 3 * block_size),
            "lnps": slice(3 * block_size, None),
        }

        def difference_metrics(actual: np.ndarray, reference: np.ndarray) -> str:
            reports = []
            for field, sl in field_slices.items():
                a, b = actual[sl], reference[sl]
                finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
                if not finite:
                    reports.append(f"{field}: finite=False")
                    continue
                delta = a - b
                l2 = float(np.linalg.norm(delta))
                linf = float(np.max(np.abs(delta)))
                rel_l2 = l2 / max(float(np.linalg.norm(b)), np.finfo(np.float64).tiny)
                rel_linf = linf / max(float(np.max(np.abs(b))), np.finfo(np.float64).tiny)
                reports.append(
                    f"{field}: L2={l2:.6e}, relL2={rel_l2:.6e}, "
                    f"Linf={linf:.6e}, relLinf={rel_linf:.6e}"
                )
            return "; ".join(reports)

        # Team-dependent batching may choose different floating-point arithmetic
        # paths. Actual GCC 15 diagnostics on the original strict test showed
        # creator ICV=1 vs worker ICV=4 differing already in serialized calls:
        # worst per-field relative L2/Linf < 5e-16, while all same-host repeats
        # (serial and concurrent) were bitwise identical. Use a tight roundoff
        # bound only for cross-host references with differing/unavailable ICV.
        # A known identical ICV still requires exact equality.
        cross_roundoff = 32.0 * np.finfo(np.float64).eps

        def cross_host_matches(
            actual: np.ndarray, reference: np.ndarray, worker_icv: dict[str, int]
        ) -> bool:
            if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
                return False
            if np.array_equal(actual, reference):
                return True
            if "omp_get_max_threads" in creator_icv and creator_icv == worker_icv:
                return False

            # Check global and each prognostic field independently; a large
            # temperature norm must not hide errors in vor/div/lnps. No absolute
            # floor: a zero reference field must still match exactly.
            for sl in field_slices.values():
                a, b = actual[sl], reference[sl]
                ref_linf = float(np.max(np.abs(b)))
                if ref_linf == 0.0:
                    if not np.array_equal(a, b):
                        return False
                    continue
                delta = a - b
                ref_l2 = float(np.linalg.norm(b))
                delta_l2 = float(np.linalg.norm(delta))
                delta_linf = float(np.max(np.abs(delta)))
                if not all(np.isfinite((ref_l2, ref_linf, delta_l2, delta_linf))):
                    return False
                if delta_l2 > cross_roundoff * ref_l2 or delta_linf > cross_roundoff * ref_linf:
                    return False
            return True

        reference_lock = threading.Lock()
        begin_concurrent = threading.Barrier(n_workers)

        def worker(i: int) -> tuple[int, list[str], list[str]]:
            icv = omp_icv()
            # Each host creates its own reference while no other host is using
            # the model. All references must exist before simultaneous apply().
            try:
                with reference_lock:
                    local_ref = reused.apply_operator(xs[i])
                    serial_again = reused.apply_operator(xs[i])
                    serial_metrics = difference_metrics(serial_again, local_ref)
                    cross_metrics = difference_metrics(local_ref, refs[i])
            except BaseException:
                begin_concurrent.abort()
                raise

            same_failures = []
            cross_failures = []
            if not (
                np.isfinite(local_ref).all()
                and np.isfinite(serial_again).all()
                and np.array_equal(serial_again, local_ref)
            ):
                same_failures.append(f"worker {i} serial same-host: {serial_metrics}")
            if not cross_host_matches(local_ref, refs[i], icv):
                cross_failures.append(f"worker {i} serialized worker vs creator: {cross_metrics}")
            print(
                f"worker {i} OpenMP ICV={icv or 'unavailable'}; "
                f"serial same-host [{serial_metrics}]; worker vs creator [{cross_metrics}]",
                flush=True,
            )

            begin_concurrent.wait(timeout=60)
            local_peak = 0
            for repeat in range(5):
                y = reused.apply_operator(xs[i])
                finite = bool(np.isfinite(y).all())
                if not (finite and np.array_equal(y, local_ref)):
                    same_failures.append(
                        f"worker {i} repeat {repeat} concurrent vs same-host: "
                        f"{difference_metrics(y, local_ref)}"
                    )
                # Same-host calls above remain bitwise strict. Cross-host
                # comparison permits measured roundoff only when ICV differs
                # or cannot be established through the loaded runtime.
                if not cross_host_matches(y, refs[i], icv):
                    cross_failures.append(
                        f"worker {i} repeat {repeat} concurrent vs creator: "
                        f"{difference_metrics(y, refs[i])}"
                    )
                cur = reused.memory_bytes
                assert cur >= mem_non_rest
                if cur > local_peak:
                    local_peak = cur
            if omp_icv() != icv:
                same_failures.append(f"worker {i} ICV changed: {icv} -> {omp_icv()}")
            return local_peak, same_failures, cross_failures

        same_failures = []
        cross_failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(worker, i) for i in range(n_workers)]
            for fut in futures:
                local_peak, same_errors, cross_errors = fut.result()
                peak_bytes = max(peak_bytes, local_peak)
                same_failures.extend(same_errors)
                cross_failures.extend(cross_errors)

        # Report strict same-host reproducibility independently, before the
        # tightly bounded creator-reference assertion. Include both diagnostics.
        assert not same_failures, "\n".join(same_failures + cross_failures)
        assert not cross_failures, "\n".join(cross_failures)

        # Each additional concurrent caller retains at most one 6-buffer ApplyScratch plus
        # one SpectralTransform ThreadScratch (capped at 4 callers here).
        single_caller_upper = (7 * reused.nlev) * level_stride * 8 + 2 * 1024 * 1024
        assert mem_non_rest <= reused.memory_bytes <= mem_non_rest + 3 * single_caller_upper
        assert peak_bytes <= mem_non_rest + 3 * single_caller_upper


def test_spectral_scratch_allocation_failure_and_retry() -> None:
    """Concurrent leased SpectralTransform::ThreadScratch bad_alloc recovers with exact memory accounting."""
    script = r"""
import concurrent.futures
import ctypes
import resource
import threading
import numpy as np
from openlbm import DryLBM


rng = np.random.default_rng(271)

with DryLBM(truncation=127, nlev=1, nlat=1024, nlon=2048, num_threads=1) as spec_a, \
     DryLBM(truncation=127, nlev=1, nlat=1024, nlon=2048, num_threads=1) as spec_b:
    g_large = np.ascontiguousarray(
        rng.standard_normal((spec_a.nlat, spec_a.nlon)), dtype=np.float64
    )
    sp_ref = spec_a.grid_to_spec_2d(g_large)
    assert np.all(np.isfinite(sp_ref))
    mem_before = spec_a.memory_bytes

    sp_tmp1 = np.empty(spec_a.nmodes, dtype=np.float64)
    sp_tmp2 = np.empty(spec_a.nmodes, dtype=np.float64)
    g_ptr = g_large.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    sp1_ptr = sp_tmp1.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    sp2_ptr = sp_tmp2.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    # SpectralTransform pre-seeds 1 ThreadScratch (~16 MiB at T127/1024x2048).
    # Two concurrent callers force a second ThreadScratch allocation which fails under +2 MiB.
    barrier = threading.Barrier(2, timeout=5.0)

    def caller(sp_ptr, reps: int) -> list[tuple[int, str]]:
        barrier.wait()
        out = []
        for _ in range(reps):
            rc = spec_a._lib.openlbm_grid_to_spec_2d(spec_a._handle, g_ptr, sp_ptr)
            err = spec_a._lib.openlbm_last_error(spec_a._handle).decode("utf-8")
            out.append((rc, err))
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        warm_barrier = threading.Barrier(2, timeout=5.0)
        for f in [pool.submit(warm_barrier.wait) for _ in range(2)]:
            f.result()

        soft_orig, hard_orig = _apply_rlimit_as(2 * 1024 * 1024)
        try:
            f1 = pool.submit(caller, sp1_ptr, 6)
            f2 = pool.submit(caller, sp2_ptr, 6)
            res = f1.result() + f2.result()
        finally:
            resource.setrlimit(resource.RLIMIT_AS, (soft_orig, hard_orig))

    failed = [(rc, err) for rc, err in res if rc != 0]
    assert len(failed) > 0, "expected concurrent ThreadScratch overflow std::bad_alloc under capped RLIMIT_AS"
    assert all("bad_alloc" in err for _, err in failed), f"unexpected errors: {failed}"

    # Pool and memory accounting remain intact after failed overflow allocation.
    assert spec_a.memory_bytes == mem_before

    # Retry on the SAME handle and on a DIFFERENT handle of the same shape.
    sp_same = spec_a.grid_to_spec_2d(g_large)
    sp_diff = spec_b.grid_to_spec_2d(g_large)
    assert np.all(np.isfinite(sp_same))
    assert np.all(np.isfinite(sp_diff))
    sp_norm = max(float(np.linalg.norm(sp_ref)), 1e-30)
    assert float(np.linalg.norm(sp_same - sp_ref)) / sp_norm < 1e-12
    assert float(np.linalg.norm(sp_diff - sp_ref)) / sp_norm < 1e-12
"""
    run_rlimit_as_subprocess(
        script,
        env_overrides={"OMP_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "1"},
        failure_context="ThreadScratch retry subprocess failed",
    )


@pytest.mark.parametrize("headroom_kib", [64, 512, 1024])
def test_multithreaded_spectral_scratch_allocation_failure_and_retry(headroom_kib: int) -> None:
    """OpenMP worker get_scratch() bad_alloc returns C error instead of SIGABRT and recovers on retry."""
    script = f"""
import concurrent.futures
import ctypes
import resource
import threading
import numpy as np
from openlbm import DryLBM


rng = np.random.default_rng(6302)

# Create T63/L2 (1024x128) with two workers (pre-seeds 2 ThreadScratch slots), plus a small T3/L2
# two-worker handle to pre-warm both pool threads' OpenMP worker teams before tightening RLIMIT_AS.
with DryLBM(truncation=63, nlev=2, nlat=1024, nlon=128, num_threads=2) as large, \\
     DryLBM(truncation=3, nlev=2, num_threads=2) as small:
    small_spec = rng.standard_normal((small.nlev, small.nmodes))

    spec_in = np.ascontiguousarray(
        rng.standard_normal((large.nlev, large.nmodes)), dtype=np.float64
    )
    grid_out1 = np.empty((large.nlev, large.nlat, large.nlon), dtype=np.float64)
    grid_out2 = np.empty((large.nlev, large.nlat, large.nlon), dtype=np.float64)
    spec_ptr = spec_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    grid1_ptr = grid_out1.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    grid2_ptr = grid_out2.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    warm_barrier = threading.Barrier(2, timeout=5.0)
    run_barrier = threading.Barrier(2, timeout=5.0)

    def warmup() -> None:
        warm_barrier.wait()
        assert np.all(np.isfinite(small.spec_to_grid_3d(small_spec)))

    def caller(grid_ptr, reps: int) -> list[tuple[int, str]]:
        run_barrier.wait()
        out = []
        for _ in range(reps):
            rc = large._lib.openlbm_spec_to_grid_3d(large._handle, spec_ptr, grid_ptr)
            err = large._lib.openlbm_last_error(large._handle).decode("utf-8")
            out.append((rc, err))
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for f in [pool.submit(warmup) for _ in range(2)]:
            f.result(timeout=10.0)

        soft_orig, hard_orig = _apply_rlimit_as({headroom_kib} * 1024)
        try:
            f1 = pool.submit(caller, grid1_ptr, 6)
            f2 = pool.submit(caller, grid2_ptr, 6)
            res = f1.result(timeout=10.0) + f2.result(timeout=10.0)
        finally:
            resource.setrlimit(resource.RLIMIT_AS, (soft_orig, hard_orig))

    failed = [(rc, err) for rc, err in res if rc != 0]
    assert len(failed) > 0, f"expected std::bad_alloc under +{headroom_kib} KiB cap"
    assert all("bad_alloc" in err for _, err in failed), (
        f"unexpected errors under +{headroom_kib} KiB cap: {{failed!r}}"
    )

    # Retry on the active 2-worker OpenMP team after restoring RLIMIT_AS.
    grid_retry = large.spec_to_grid_3d(spec_in)
    assert np.all(np.isfinite(grid_retry))
    assert large._lib.openlbm_last_error(large._handle) == b""

    # Verify exact agreement against 2D level-by-level reference.
    ref = np.stack([large.spec_to_grid_2d(spec_in[k]) for k in range(large.nlev)], axis=0)
    ref_norm = max(float(np.linalg.norm(ref)), 1e-30)
    assert float(np.linalg.norm(grid_retry - ref)) / ref_norm < 1e-12
"""
    run_rlimit_as_subprocess(
        script,
        env_overrides={"MALLOC_ARENA_MAX": "1"},
        failure_context=f"Multithreaded ThreadScratch retry subprocess failed for +{headroom_kib} KiB",
    )


def test_handle_remains_valid_after_failed_set_basic_state() -> None:
    """Failed set_basic_state under RLIMIT_AS preserves prior basic state and handle validity."""
    script = r"""
import resource
import numpy as np
from openlbm import DryLBM


rng = np.random.default_rng(708)

with DryLBM(truncation=42, nlev=20, num_threads=2) as model:
    x = rng.standard_normal(model.state_size)
    f = rng.standard_normal(model.state_size) * 1e-6
    y_before = model.apply_operator(x)
    assert np.all(np.isfinite(y_before))

    u_jet = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
    for k in range(model.nlev):
        u_jet[k, :, :] = (25.0 * np.sin(np.pi * model.sigma[k])) * (
            np.cos(np.deg2rad(model.lat))[:, None] ** 2
        )

    soft_orig, hard_orig = _apply_rlimit_as(2 * 1024 * 1024)
    caught = None
    try:
        model.set_basic_state(u=u_jet, warn_subtruncation=False)
    except RuntimeError as exc:
        caught = str(exc)
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (soft_orig, hard_orig))

    assert caught is not None and "bad_alloc" in caught, f"expected bad_alloc, got: {caught!r}"

    # Prior basic state and operator must remain intact and usable.
    y_after = model.apply_operator(x)
    ref_norm = max(float(np.linalg.norm(y_before)), 1e-30)
    assert float(np.linalg.norm(y_after - y_before)) / ref_norm < 1e-12

    sol_rest, _ = model.solve_steady_spec(f, max_iter=1)
    assert np.all(np.isfinite(sol_rest))

    # Subsequent set_basic_state and solve succeed cleanly.
    model.set_basic_state(u=u_jet, warn_subtruncation=False)
    y_jet = model.apply_operator(x)
    assert np.all(np.isfinite(y_jet))
"""
    run_rlimit_as_subprocess(
        script,
        env_overrides={"MALLOC_ARENA_MAX": "1"},
        failure_context="Handle-validity subprocess failed",
    )


@pytest.mark.skipif(
    sys.platform != "linux", reason="C++ operator new interposition test requires Linux"
)
def test_warmed_3d_apply_zero_alloc_and_tile_scratch_oom_retry(tmp_path: pathlib.Path) -> None:
    """Warmed 3D apply() performs zero heap allocations and grows tile scratch transactionally on OOM."""
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("No C++ compiler found on PATH")

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    include_dir = repo_root / "cpp" / "include"
    lib_path = find_library().resolve()

    cpp_src = tmp_path / "tile_scratch_zero_alloc_oom_test.cpp"
    exe_path = tmp_path / "tile_scratch_zero_alloc_oom_test"
    cpp_src.write_text(
        r"""
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/spectral.hpp"
#include "openlbm/state.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
std::atomic<bool> g_count_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};
// When >= 0, fail the (g_fail_countdown == 0)-th allocation on any thread.
std::atomic<int> g_fail_countdown{-1};
}  // namespace

void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    int cur = g_fail_countdown.load(std::memory_order_relaxed);
    while (cur >= 0) {
        if (g_fail_countdown.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
            if (cur == 0) {
                throw std::bad_alloc();
            }
            break;
        }
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void* operator new(std::size_t sz, std::align_val_t al) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    int cur = g_fail_countdown.load(std::memory_order_relaxed);
    while (cur >= 0) {
        if (g_fail_countdown.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
            if (cur == 0) {
                throw std::bad_alloc();
            }
            break;
        }
    }
    std::size_t align = static_cast<std::size_t>(al);
    if (align < sizeof(void*)) align = sizeof(void*);
    if (sz == 0) sz = align;
    void* p = nullptr;
    if (posix_memalign(&p, align, sz) != 0 || !p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz, std::align_val_t al) {
    return ::operator new(sz, al);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

static bool require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        return false;
    }
    return true;
}

static double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num) / std::max(1e-30, std::sqrt(den));
}

int main() {
    using namespace openlbm;
    bool ok = true;

#ifdef _OPENMP
    omp_set_num_threads(1);
#endif

    Config cfg = Config::make_default(15, 8);
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega,
        cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    for (int k = 0; k < grid.nlev; ++k) {
        for (int j = 0; j < grid.nlat; ++j) {
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            for (int i = 0; i < grid.nlon; ++i) {
                const std::size_t idx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * grid.nlon + i;
                bs.u[idx] = 20.0 * c * (1.0 + 0.1 * std::cos(grid.lon_rad[static_cast<std::size_t>(i)]));
                bs.v[idx] = 2.0 * c * std::sin(grid.lon_rad[static_cast<std::size_t>(i)]);
                bs.T[idx] = bs.T0[static_cast<std::size_t>(k)] + 5.0 * c;
            }
        }
    }
    for (std::size_t idx = 0; idx < n2d; ++idx) {
        bs.ps[idx] = bs.ps0;
    }

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);

    State x(grid), y_ref(grid), y(grid);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x.data[i] = 1e-6 * std::sin(0.07 * static_cast<double>(i + 1));
    }

    // 1. Warmed 1-thread 3D apply() performs zero dynamic allocations.
    op.apply(x, y_ref);
    g_alloc_count.store(0, std::memory_order_seq_cst);
    g_count_allocs.store(true, std::memory_order_seq_cst);
    for (int iter = 0; iter < 5; ++iter) {
        op.apply(x, y);
    }
    g_count_allocs.store(false, std::memory_order_seq_cst);
    ok &= require(g_alloc_count.load(std::memory_order_seq_cst) == 0, "1-thread warmed apply zero allocs");
    ok &= require(rel_l2(y.data, y_ref.data) < 1e-12, "1-thread warmed apply matches ref");

    // 2. Transactional OOM rollback during SpectralTransform::ensure_scratch_capacity(16).
    const std::size_t spec_mem_before = spec.memory_bytes();
    bool spec_threw = false;
    g_fail_countdown.store(3, std::memory_order_seq_cst);
    try {
        spec.ensure_scratch_capacity(16);
    } catch (const std::bad_alloc&) {
        spec_threw = true;
    }
    g_fail_countdown.store(-1, std::memory_order_seq_cst);
    ok &= require(spec_threw, "ensure_scratch_capacity threw bad_alloc under fault injection");
    ok &= require(spec.memory_bytes() == spec_mem_before, "spec.memory_bytes unchanged on transactional OOM");
    spec.ensure_scratch_capacity(4);
    ok &= require(spec.memory_bytes() > spec_mem_before, "spec.memory_bytes grew after retry");

#ifdef _OPENMP
    // 3. Raise thread count 1 -> 4 and inject OOM on each of the 4 tile vectors in ensure_tile_threads().
    const std::size_t op_mem_1thr = op.memory_bytes();
    for (int fail_idx = 0; fail_idx < 4; ++fail_idx) {
        omp_set_num_threads(4);
        bool threw = false;
        g_fail_countdown.store(fail_idx, std::memory_order_seq_cst);
        try {
            op.apply(x, y);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        g_fail_countdown.store(-1, std::memory_order_seq_cst);
        ok &= require(threw, "ensure_tile_threads threw bad_alloc on injected failure");
        ok &= require(op.memory_bytes() == op_mem_1thr, "op.memory_bytes exact after transactional rollback");

        // Existing 1-thread scratch must remain usable with zero allocations.
        omp_set_num_threads(1);
        g_alloc_count.store(0, std::memory_order_seq_cst);
        g_count_allocs.store(true, std::memory_order_seq_cst);
        op.apply(x, y);
        g_count_allocs.store(false, std::memory_order_seq_cst);
        ok &= require(g_alloc_count.load(std::memory_order_seq_cst) == 0, "post-rollback 1-thread apply zero allocs");
        ok &= require(rel_l2(y.data, y_ref.data) < 1e-12, "post-rollback 1-thread apply matches ref");
    }

    // 4. Retry at 4 threads succeeds, accounts for all 4 tile buffers in memory_bytes(),
    //    and subsequent warmed 4-thread apply() calls perform zero heap allocations.
    omp_set_num_threads(4);
    op.apply(x, y);
    ok &= require(rel_l2(y.data, y_ref.data) < 1e-12, "4-thread retry apply matches ref");
    const std::size_t K_sz = static_cast<std::size_t>(grid.nlev);
    const std::size_t expected_tile_delta =
        (4U - 1U) * (3U * K_sz + (K_sz + 1U)) * 64U * sizeof(double);
    ok &= require(
        op.memory_bytes() >= op_mem_1thr + expected_tile_delta,
        "op.memory_bytes accounts for grown per-worker tile scratch"
    );

    g_alloc_count.store(0, std::memory_order_seq_cst);
    g_count_allocs.store(true, std::memory_order_seq_cst);
    for (int iter = 0; iter < 5; ++iter) {
        op.apply(x, y);
    }
    g_count_allocs.store(false, std::memory_order_seq_cst);
    ok &= require(g_alloc_count.load(std::memory_order_seq_cst) == 0, "4-thread warmed apply zero allocs");
    ok &= require(rel_l2(y.data, y_ref.data) < 1e-12, "4-thread warmed apply matches ref");
#endif

    return ok ? 0 : 1;
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-fopenmp",
        f"-I{include_dir}",
        str(cpp_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False, timeout=60)
    assert run.returncode == 0, (
        f"Tile-scratch zero-alloc/OOM test failed (rc={run.returncode})\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="C++ pthread_mutex_lock / operator new interposition test requires Linux",
)
def test_swap_state_lock_failure_rolls_back_without_partial_commit(tmp_path: pathlib.Path) -> None:
    """LinearOperator::swap_state propagates lock std::system_error and OOM with original state intact."""
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("No C++ compiler found on PATH")

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    include_dir = repo_root / "cpp" / "include"
    lib_path = find_library().resolve()

    cpp_src = tmp_path / "swap_state_rollback_test.cpp"
    exe_path = tmp_path / "swap_state_rollback_test"
    cpp_src.write_text(
        r"""
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/spectral.hpp"
#include "openlbm/state.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <new>
#include <pthread.h>
#include <system_error>
#include <vector>

namespace {
std::atomic<std::uintptr_t> g_target_begin{0};
std::atomic<std::uintptr_t> g_target_end{0};
std::atomic<int> g_lock_fail_countdown{-1};
std::atomic<int> g_trylock_busy_countdown{-1};
std::atomic<int> g_alloc_fail_countdown{-1};
}  // namespace

extern "C" int pthread_mutex_lock(pthread_mutex_t* mutex) {
    using LockFn = int (*)(pthread_mutex_t*);
    static LockFn real_lock = reinterpret_cast<LockFn>(dlsym(RTLD_NEXT, "pthread_mutex_lock"));
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(mutex);
    const std::uintptr_t begin = g_target_begin.load(std::memory_order_acquire);
    const std::uintptr_t end = g_target_end.load(std::memory_order_acquire);
    if (begin != 0 && addr >= begin && addr < end) {
        int cur = g_lock_fail_countdown.load(std::memory_order_relaxed);
        while (cur >= 0) {
            if (g_lock_fail_countdown.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
                if (cur == 0) {
                    return EAGAIN;
                }
                break;
            }
        }
    }
    return real_lock(mutex);
}

extern "C" int pthread_mutex_trylock(pthread_mutex_t* mutex) {
    using TryLockFn = int (*)(pthread_mutex_t*);
    static TryLockFn real_trylock =
        reinterpret_cast<TryLockFn>(dlsym(RTLD_NEXT, "pthread_mutex_trylock"));
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(mutex);
    const std::uintptr_t begin = g_target_begin.load(std::memory_order_acquire);
    const std::uintptr_t end = g_target_end.load(std::memory_order_acquire);
    if (begin != 0 && addr >= begin && addr < end) {
        int cur = g_trylock_busy_countdown.load(std::memory_order_relaxed);
        while (cur >= 0) {
            if (g_trylock_busy_countdown.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
                if (cur == 0) {
                    return EBUSY;
                }
                break;
            }
        }
    }
    return real_trylock(mutex);
}

void* operator new(std::size_t sz) {
    int cur = g_alloc_fail_countdown.load(std::memory_order_relaxed);
    while (cur >= 0) {
        if (g_alloc_fail_countdown.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
            if (cur == 0) {
                throw std::bad_alloc();
            }
            break;
        }
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

static bool require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        return false;
    }
    return true;
}

static double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num) / std::max(1e-30, std::sqrt(den));
}

static openlbm::BasicState make_3d_bs(const openlbm::Grid& grid, double jet_amp, double t0_offset) {
    openlbm::BasicState bs;
    bs.allocate_3d(grid);
    bs.is_rest = false;
    bs.T0 = openlbm::default_temperature_profile(grid.sigma);
    for (double& t : bs.T0) {
        t += t0_offset;
    }
    bs.ps0 = grid.p_ref;
    const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    for (int k = 0; k < grid.nlev; ++k) {
        for (int j = 0; j < grid.nlat; ++j) {
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            for (int i = 0; i < grid.nlon; ++i) {
                const std::size_t idx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * grid.nlon + i;
                bs.u[idx] = jet_amp * c * (1.0 + 0.1 * std::cos(grid.lon_rad[static_cast<std::size_t>(i)]));
                bs.v[idx] = 2.0 * c * std::sin(grid.lon_rad[static_cast<std::size_t>(i)]);
                bs.T[idx] = bs.T0[static_cast<std::size_t>(k)] + 5.0 * c;
                bs.abs_vor[idx] = grid.coriolis[static_cast<std::size_t>(j)];
            }
        }
    }
    for (std::size_t idx = 0; idx < n2d; ++idx) {
        bs.ps[idx] = bs.ps0;
    }
    return bs;
}

int main() {
    using namespace openlbm;
    bool ok = true;

    Config cfg = Config::make_default(10, 5);
    cfg.num_threads = 1;
    Grid grid = Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev,
        cfg.sigma.data(), cfg.radius, cfg.omega,
        cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref
    );
    SpectralTransform spec(grid);

    BasicState bs1 = make_3d_bs(grid, 15.0, 0.0);
    BasicState bs2 = make_3d_bs(grid, 35.0, 20.0);

    LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs1);

    State x(grid), y_apply_1(grid), y_precond_1(grid), y_imex_1(grid), y_tmp(grid);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x.data[i] = 1e-6 * std::sin(0.11 * static_cast<double>(i + 1));
    }

    // Warm apply scratch, preconditioner workspace, and IMEX LU cache/workspace on bs1.
    op.apply(x, y_apply_1);
    op.apply_preconditioner(x, y_precond_1);
    op.solve_imex_step(1e-4, x.data.data(), y_imex_1.data.data());
    const std::size_t mem_1 = op.memory_bytes();

    // 1. Candidate-build std::bad_alloc during set_basic_state(bs2) leaves op intact on bs1.
    //    With lazy preconditioner initialization and in-place bs_cache_ reuse, same-grid
    //    3D-to-3D set_basic_state performs only the C_gw candidate allocation, so fail on 0.
    bool oom_threw = false;
    g_alloc_fail_countdown.store(0, std::memory_order_seq_cst);
    try {
        op.set_basic_state(bs2);
    } catch (const std::bad_alloc&) {
        oom_threw = true;
    }
    g_alloc_fail_countdown.store(-1, std::memory_order_seq_cst);
    ok &= require(oom_threw, "set_basic_state threw bad_alloc on candidate allocation failure");
    ok &= require(op.memory_bytes() == mem_1, "memory_bytes preserved after candidate OOM");
    op.apply(x, y_tmp);
    ok &= require(rel_l2(y_tmp.data, y_apply_1.data) < 1e-12, "apply preserved after candidate OOM");

    // 2. Lock acquisition failure (std::system_error) on each of the 5 mutexes in commit lock
    //    must propagate failure and leave op completely intact on bs1 (no partial commit).
    //    std::scoped_lock(m0, m1, m2, m3, m4) calls m0.lock() then m1..m4.try_lock(); returning
    //    EBUSY on try_lock for mutex k (k >= 1) forces std::lock to release m0..m_{k-1} and
    //    call m_k.lock(), where EAGAIN triggers std::system_error.
    const std::uintptr_t op_begin = reinterpret_cast<std::uintptr_t>(&op);
    const std::uintptr_t op_end = op_begin + sizeof(LinearOperator);
    for (int fail_lock_idx = 0; fail_lock_idx < 5; ++fail_lock_idx) {
        bool sys_err_threw = false;
        g_target_begin.store(op_begin, std::memory_order_release);
        g_target_end.store(op_end, std::memory_order_release);
        if (fail_lock_idx == 0) {
            g_trylock_busy_countdown.store(-1, std::memory_order_seq_cst);
            g_lock_fail_countdown.store(0, std::memory_order_seq_cst);
        } else {
            g_trylock_busy_countdown.store(fail_lock_idx - 1, std::memory_order_seq_cst);
            g_lock_fail_countdown.store(1, std::memory_order_seq_cst);
        }
        try {
            op.set_basic_state(bs2);
        } catch (const std::system_error&) {
            sys_err_threw = true;
        }
        g_lock_fail_countdown.store(-1, std::memory_order_seq_cst);
        g_trylock_busy_countdown.store(-1, std::memory_order_seq_cst);
        g_target_begin.store(0, std::memory_order_release);
        g_target_end.store(0, std::memory_order_release);

        ok &= require(sys_err_threw, "swap_state propagated std::system_error on mutex lock failure");
        ok &= require(op.memory_bytes() == mem_1, "memory_bytes exact after swap_state lock failure");

        op.apply(x, y_tmp);
        ok &= require(rel_l2(y_tmp.data, y_apply_1.data) < 1e-12, "apply intact on bs1 after lock failure");
        op.apply_preconditioner(x, y_tmp);
        ok &= require(rel_l2(y_tmp.data, y_precond_1.data) < 1e-12, "preconditioner intact on bs1 after lock failure");
        op.solve_imex_step(1e-4, x.data.data(), y_tmp.data.data());
        ok &= require(rel_l2(y_tmp.data, y_imex_1.data) < 1e-12, "IMEX cache/step intact on bs1 after lock failure");
    }

    // 3. Subsequent clean set_basic_state(bs2) succeeds and matches a fresh operator on bs2.
    op.set_basic_state(bs2);
    LinearOperator fresh_bs2(grid, spec, cfg);
    fresh_bs2.set_basic_state(bs2);

    State y_apply_2(grid), y_precond_2(grid), y_imex_2(grid);
    fresh_bs2.apply(x, y_apply_2);
    fresh_bs2.apply_preconditioner(x, y_precond_2);
    fresh_bs2.solve_imex_step(1e-4, x.data.data(), y_imex_2.data.data());

    ok &= require(rel_l2(y_apply_2.data, y_apply_1.data) > 1e-3, "bs2 differs from bs1");
    op.apply(x, y_tmp);
    ok &= require(rel_l2(y_tmp.data, y_apply_2.data) < 1e-12, "retry apply matches fresh bs2");
    op.apply_preconditioner(x, y_tmp);
    ok &= require(rel_l2(y_tmp.data, y_precond_2.data) < 1e-12, "retry preconditioner matches fresh bs2");
    op.solve_imex_step(1e-4, x.data.data(), y_tmp.data.data());
    ok &= require(rel_l2(y_tmp.data, y_imex_2.data) < 1e-12, "retry IMEX step matches fresh bs2");

    return ok ? 0 : 1;
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-rdynamic",
        f"-I{include_dir}",
        str(cpp_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        "-ldl",
        "-pthread",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False, timeout=60)
    assert run.returncode == 0, (
        f"swap_state rollback test failed (rc={run.returncode})\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


@pytest.mark.parametrize("vertical_scheme", ["simmons_burridge", "arakawa_suarez"])
def test_apply_operator_in_place_aliasing_schemes_and_sigma_orderings(
    vertical_scheme: str,
) -> None:
    """In-place Phase 2 aliasing preserves same-thread bit-exactness, independent reference agreement,
    tight 1-vs-4-thread consistency, and top-down vs bottom-up sigma ordering across vertical schemes.
    """
    rng = np.random.default_rng(2026)
    sigma_td = np.linspace(0.05, 0.95, 10)
    sigma_bu = sigma_td[::-1].copy()

    def _flip_vertical(vec: np.ndarray, nlev: int, nmodes: int) -> np.ndarray:
        out = vec.copy()
        for field_idx in range(3):
            off = field_idx * nlev * nmodes
            slab = out[off : off + nlev * nmodes].reshape(nlev, nmodes)
            out[off : off + nlev * nmodes] = slab[::-1].reshape(-1)
        return out

    def _field_slices(nlev: int, nmodes: int) -> tuple[tuple[str, slice], ...]:
        s3 = nlev * nmodes
        return (
            ("vor", slice(0, s3)),
            ("div", slice(s3, 2 * s3)),
            ("T", slice(2 * s3, 3 * s3)),
            ("ps", slice(3 * s3, 3 * s3 + nmodes)),
        )

    outputs = {}
    for label, sigma in (("top_down", sigma_td), ("bottom_up", sigma_bu)):
        with (
            DryLBM(
                truncation=21,
                nlev=10,
                sigma=sigma,
                vertical_scheme=vertical_scheme,
                num_threads=1,
            ) as m1,
            DryLBM(
                truncation=21,
                nlev=10,
                sigma=sigma,
                vertical_scheme=vertical_scheme,
                num_threads=4,
            ) as m4,
            DryLBM(
                truncation=21,
                nlev=10,
                sigma=sigma,
                vertical_scheme=vertical_scheme,
                num_threads=1,
            ) as m_rest,
        ):
            nlev = m1.nlev
            nmodes = m1.nmodes
            if label == "top_down":
                x_td = rng.standard_normal(m1.state_size) * 1e-5
                z_td = rng.standard_normal(m1.state_size) * 1e-5
                # Global-mean (n=0) vor/div are identically zero on the sphere.
                for k in range(nlev):
                    x_td[k * nmodes] = 0.0
                    x_td[(nlev + k) * nmodes] = 0.0
                    z_td[k * nmodes] = 0.0
                    z_td[(nlev + k) * nmodes] = 0.0
                x = x_td
                z = z_td
            else:
                x = _flip_vertical(x_td, nlev, nmodes)
                z = _flip_vertical(z_td, nlev, nmodes)

            # 1. Independent reference gate: uniform 3D basic state through aliased ApplyScratch
            # must match the pure-spectral resting fast path (which does not use ApplyScratch).
            T0 = np.linspace(220.0, 280.0, nlev, dtype=np.float64)
            if label == "bottom_up":
                T0 = T0[::-1].copy()
            ps0 = 100500.0
            m_rest.set_basic_state_rest(T0_profile=T0, ps0=ps0)
            y_rest = m_rest.apply_operator(x)

            u0 = np.zeros((nlev, m1.nlat, m1.nlon), dtype=np.float64)
            v0 = np.zeros_like(u0)
            T_unif = np.broadcast_to(T0[:, None, None], u0.shape).copy()
            ps_unif = np.full((m1.nlat, m1.nlon), ps0, dtype=np.float64)
            m1.set_basic_state(u=u0, v=v0, T=T_unif, ps=ps_unif)
            m4.set_basic_state(u=u0, v=v0, T=T_unif, ps=ps_unif)
            y1_unif = m1.apply_operator(x)
            y4_unif = m4.apply_operator(x)
            rel_unif_1 = float(np.linalg.norm(y1_unif - y_rest) / np.linalg.norm(y_rest))
            rel_unif_4 = float(np.linalg.norm(y4_unif - y_rest) / np.linalg.norm(y_rest))
            assert rel_unif_1 < 1e-12, (
                f"{vertical_scheme}/{label}: 1-thread uniform 3D vs resting rel_l2={rel_unif_1:.3e}"
            )
            assert rel_unif_4 < 1e-12, (
                f"{vertical_scheme}/{label}: 4-thread uniform 3D vs resting rel_l2={rel_unif_4:.3e}"
            )

            # 2. Full 3D non-resting basic state: bit-exact same-thread repeatability (including
            # after an intervening perturbation that overwrites all aliased scratch buffers),
            # strict linearity, and tight scale-aware 1-thread vs 4-thread agreement.
            lat_rad = np.deg2rad(m1.lat)
            lon_rad = np.deg2rad(m1.lon)
            u = (
                20.0
                * np.sin(np.pi * m1.sigma)[:, None, None]
                * (np.cos(lat_rad)[None, :, None] ** 2)
                + 3.0 * np.cos(2.0 * lon_rad)[None, None, :]
            )
            v = (
                2.5
                * np.sin(2.0 * np.pi * m1.sigma)[:, None, None]
                * np.sin(lat_rad)[None, :, None]
                * np.sin(2.0 * lon_rad)[None, None, :]
            )
            T = (
                250.0
                + 30.0 * m1.sigma[:, None, None]
                + 5.0 * np.cos(lat_rad)[None, :, None] * np.cos(lon_rad)[None, None, :]
            )
            ps = 1e5 + 500.0 * np.cos(lat_rad)[:, None] * np.cos(lon_rad)[None, :]
            m1.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=True)
            m4.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=True)

            y1_a = m1.apply_operator(x)
            y1_b = m1.apply_operator(x)
            y1_z = m1.apply_operator(z)
            y1_c = m1.apply_operator(x)

            y4_a = m4.apply_operator(x)
            y4_b = m4.apply_operator(x)
            _ = m4.apply_operator(z)
            y4_c = m4.apply_operator(x)

            assert np.array_equal(y1_a.view(np.uint64), y1_b.view(np.uint64))
            assert np.array_equal(y1_a.view(np.uint64), y1_c.view(np.uint64))
            assert np.array_equal(y4_a.view(np.uint64), y4_b.view(np.uint64))
            assert np.array_equal(y4_a.view(np.uint64), y4_c.view(np.uint64))

            # Cross-thread-count calls partition levels across different Legendre GEMM panel
            # widths under -ffp-contract=fast, so assert tight machine-epsilon agreement rather
            # than cross-thread uint64 bit-equality.
            rel_mt = float(np.linalg.norm(y4_a - y1_a) / np.linalg.norm(y1_a))
            assert rel_mt < 1e-14, (
                f"{vertical_scheme}/{label}: 1-thread vs 4-thread rel_l2={rel_mt:.3e}"
            )
            for fname, sl in _field_slices(nlev, nmodes):
                f_scale = float(np.max(np.abs(y1_a[sl])))
                f_max_abs = float(np.max(np.abs(y4_a[sl] - y1_a[sl])))
                assert f_max_abs <= 1e-14 * max(f_scale, 1e-30), (
                    f"{vertical_scheme}/{label}/{fname}: 1-thread vs 4-thread "
                    f"max_abs={f_max_abs:.3e}, scale={f_scale:.3e}"
                )

            a_coeff, b_coeff = 1.73, -0.89
            y1_lin = m1.apply_operator(a_coeff * x + b_coeff * z)
            expected_lin = a_coeff * y1_a + b_coeff * y1_z
            rel_lin = float(np.linalg.norm(y1_lin - expected_lin) / np.linalg.norm(expected_lin))
            assert rel_lin < 1e-12, f"{vertical_scheme}/{label}: linearity rel_l2={rel_lin:.3e}"

            outputs[label] = (y1_a, y4_a, nlev, nmodes)

    y1_td, y4_td, nlev, nmodes = outputs["top_down"]
    y1_bu, y4_bu, _, _ = outputs["bottom_up"]
    y1_bu_flipped = _flip_vertical(y1_bu, nlev, nmodes)
    y4_bu_flipped = _flip_vertical(y4_bu, nlev, nmodes)
    rel_l2_1 = float(np.linalg.norm(y1_td - y1_bu_flipped) / np.linalg.norm(y1_td))
    rel_l2_4 = float(np.linalg.norm(y4_td - y4_bu_flipped) / np.linalg.norm(y4_td))
    assert rel_l2_1 < 1e-13, (
        f"{vertical_scheme}: 1-thread top-down vs bottom-up rel_l2={rel_l2_1:.3e}"
    )
    assert rel_l2_4 < 1e-13, (
        f"{vertical_scheme}: 4-thread top-down vs bottom-up rel_l2={rel_l2_4:.3e}"
    )


def test_openmp_thread_count_scoped_per_handle_and_reported_accurately() -> None:
    """DryLBM.num_threads reports effective clamped threads and handles do not mutate each other."""
    with DryLBM(truncation=7, nlev=4, num_threads=0) as m_default:
        assert m_default.num_threads >= 1
        default_threads = m_default.num_threads

        with DryLBM(truncation=7, nlev=4, num_threads=1) as m1:
            assert m1.num_threads == 1
            # Creating m1 must not change m_default's effective thread count
            assert int(m_default._lib.openlbm_get_num_threads(m_default._handle)) == default_threads

        # Failed creation with num_threads=1 must not affect default or sibling handles
        with pytest.raises((ValueError, RuntimeError)):
            DryLBM(truncation=7, nlev=4, nlat=3, nlon=8, num_threads=1)

        assert int(m_default._lib.openlbm_get_num_threads(m_default._handle)) == default_threads

        with DryLBM(truncation=7, nlev=4, num_threads=999999) as m_huge:
            assert 1 <= m_huge.num_threads <= 256
            assert m_huge.num_threads < 999999
            cap = m_huge.num_threads

        with DryLBM(truncation=7, nlev=4, num_threads=4) as m4:
            assert m4.num_threads == min(4, cap)
            with DryLBM(truncation=7, nlev=4, num_threads=1) as m1_inner:
                assert m1_inner.num_threads == 1
                assert int(m4._lib.openlbm_get_num_threads(m4._handle)) == min(4, cap)

    # NULL handle returns 0
    assert int(m_default._lib.openlbm_get_num_threads(None)) == 0
    # Accessing num_threads after close raises RuntimeError (matching memory_bytes)
    with pytest.raises(RuntimeError, match="closed"):
        _ = m_default.num_threads


def _load_omp_runtime() -> tuple[Callable[[], int], Callable[[int], None]] | None:
    """Return (omp_get_max_threads, omp_set_num_threads) from the active OpenMP runtime, if any."""
    candidates: list[str] = [str(get_lib().path)]
    if sys.platform == "win32":
        candidates.extend(["vcomp140.dll", "vcomp140d.dll"])
    elif sys.platform == "darwin":
        candidates.extend(["libomp.dylib", "libgomp.1.dylib"])
    else:
        candidates.extend(["libgomp.so.1", "libomp.so", "libomp.so.5"])

    for candidate in candidates:
        try:
            rt = ctypes.CDLL(candidate)
            get_max = rt.omp_get_max_threads
            set_num = rt.omp_set_num_threads
        except (OSError, AttributeError):
            continue
        get_max.argtypes = []
        get_max.restype = ctypes.c_int
        set_num.argtypes = [ctypes.c_int]
        set_num.restype = None
        return get_max, set_num
    return None


def test_openmp_auto_budget_num_threads_reflects_calling_thread_dynamically() -> None:
    """DryLBM(num_threads=0).num_threads dynamically tracks each calling thread's OpenMP limit."""
    omp = _load_omp_runtime()
    if omp is None:
        pytest.skip("OpenMP runtime symbols not available via ctypes")
    omp_get_max_threads, omp_set_num_threads = omp

    with DryLBM(truncation=7, nlev=4, num_threads=999999) as m_cap:
        cap = m_cap.num_threads
    if cap < 2:
        pytest.skip(f"OpenMP thread cap ({cap}) < 2; cannot distinguish per-thread limits")

    limit_main = min(2, cap)
    limit_w1 = 1
    limit_w2 = min(3, cap)

    orig_max = int(omp_get_max_threads())
    try:
        omp_set_num_threads(limit_main)
        with (
            DryLBM(truncation=7, nlev=4, num_threads=0) as model_auto,
            DryLBM(truncation=7, nlev=4, num_threads=limit_main) as model_explicit,
        ):
            assert model_auto.num_threads == limit_main
            assert model_explicit.num_threads == limit_main

            # Probe whether the active OpenMP runtime scopes omp_set_num_threads()
            # per calling thread (OpenMP >= 3.0, e.g. libgomp/libomp) or process-wide
            # (MSVC OpenMP 2.0 vcomp140.dll).
            def _probe_worker() -> int:
                omp_set_num_threads(limit_w1)
                return int(omp_get_max_threads())

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as probe_pool:
                probe_seen = probe_pool.submit(_probe_worker).result(timeout=10.0)
            assert probe_seen == limit_w1
            per_thread_icv = int(omp_get_max_threads()) == limit_main

            omp_set_num_threads(limit_main)
            assert model_auto.num_threads == limit_main
            assert model_explicit.num_threads == limit_main

            if per_thread_icv:
                barrier = threading.Barrier(2, timeout=5.0)

                def worker(thread_limit: int) -> tuple[int, int, int]:
                    omp_set_num_threads(thread_limit)
                    barrier.wait()
                    py_auto = model_auto.num_threads
                    c_auto = int(model_auto._lib.openlbm_get_num_threads(model_auto._handle))
                    py_explicit = model_explicit.num_threads
                    return (py_auto, c_auto, py_explicit)

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(worker, limit_w1)
                    f2 = pool.submit(worker, limit_w2)
                    res_w1 = f1.result(timeout=10.0)
                    res_w2 = f2.result(timeout=10.0)

                assert res_w1 == (limit_w1, limit_w1, limit_main)
                assert res_w2 == (limit_w2, limit_w2, limit_main)
                assert model_auto.num_threads == limit_main
                assert model_explicit.num_threads == limit_main
            else:
                # Process-global OpenMP 2.0 runtime (e.g. MSVC vcomp140.dll):
                # verify dynamic tracking across worker threads sequentially without
                # racing on the shared nthreads-var ICV.
                def seq_worker(thread_limit: int) -> tuple[int, int, int]:
                    omp_set_num_threads(thread_limit)
                    py_auto = model_auto.num_threads
                    c_auto = int(model_auto._lib.openlbm_get_num_threads(model_auto._handle))
                    py_explicit = model_explicit.num_threads
                    return (py_auto, c_auto, py_explicit)

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    assert pool.submit(seq_worker, limit_w1).result(timeout=10.0) == (
                        limit_w1,
                        limit_w1,
                        limit_main,
                    )
                    assert pool.submit(seq_worker, limit_w2).result(timeout=10.0) == (
                        limit_w2,
                        limit_w2,
                        limit_main,
                    )
                omp_set_num_threads(limit_main)
                assert model_auto.num_threads == limit_main
                assert model_explicit.num_threads == limit_main

            # Changing the calling thread's OpenMP limit also updates model_auto.num_threads
            omp_set_num_threads(limit_w1)
            assert model_auto.num_threads == limit_w1
            assert model_explicit.num_threads == limit_main
    finally:
        omp_set_num_threads(orig_max)


def test_openmp_create_does_not_mutate_global_omp_max_threads(tmp_path: pathlib.Path) -> None:
    """C++ harness: openlbm_create(_v2) with num_threads=1 (success & failure) leaves omp_get_max_threads() untouched."""
    if sys.platform == "win32":
        pytest.skip("POSIX C++ OpenMP harness")

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = get_lib().path
    include_dir = pathlib.Path(__file__).resolve().parent.parent / "cpp" / "include"
    cpp_src = tmp_path / "omp_isolation_test.cpp"
    exe_path = tmp_path / "omp_isolation_test"

    cpp_src.write_text(
        r"""
#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "openlbm/c_api.hpp"

static bool require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

int main() {
    bool ok = true;
#ifdef _OPENMP
    omp_set_num_threads(4);
    const int initial_max = omp_get_max_threads();
    ok &= require(initial_max == 4, "initial omp_get_max_threads() == 4");
#endif

    // 1. Succeeding openlbm_create_v2 with num_threads=4 and sibling num_threads=1
    OpenLBMConfigV2 cfg4{};
    ok &= require(openlbm_default_config_v2(&cfg4, sizeof(cfg4), 7, 4) == 0, "default_v2 cfg4");
    cfg4.num_threads = 4;
    OpenLBMHandle* h4 = openlbm_create_v2(&cfg4);
    ok &= require(h4 != nullptr, "h4 created");

    OpenLBMConfigV2 cfg1{};
    ok &= require(openlbm_default_config_v2(&cfg1, sizeof(cfg1), 7, 4) == 0, "default_v2 cfg1");
    cfg1.num_threads = 1;
    OpenLBMHandle* h1 = openlbm_create_v2(&cfg1);
    ok &= require(h1 != nullptr, "h1 created");

#ifdef _OPENMP
    ok &= require(omp_get_max_threads() == initial_max,
                  "omp_get_max_threads() unchanged after openlbm_create_v2(num_threads=1)");
#endif
    ok &= require(openlbm_get_num_threads(h1) == 1, "openlbm_get_num_threads(h1) == 1");
    ok &= require(openlbm_get_num_threads(h4) >= 1, "openlbm_get_num_threads(h4) >= 1");
#ifdef _OPENMP
    const int expected_h4 = (4 < 2 * omp_get_num_procs()) ? 4 : (2 * omp_get_num_procs());
    ok &= require(openlbm_get_num_threads(h4) == expected_h4,
                  "h4 retains its own thread count after h1 creation");
    if (expected_h4 > 1) {
        ok &= require(openlbm_memory_bytes(h4) > openlbm_memory_bytes(h1),
                      "h4 preallocates multi-thread scratch while h1 stays single-threaded");
    }
#endif

    // 2. Failing openlbm_create_v2 with num_threads=1 (invalid nlon=5, not power of 2)
    OpenLBMConfigV2 cfg_bad{};
    ok &= require(openlbm_default_config_v2(&cfg_bad, sizeof(cfg_bad), 7, 4) == 0, "default_v2 bad");
    cfg_bad.num_threads = 1;
    cfg_bad.nlat = 16;
    cfg_bad.nlon = 5;
    OpenLBMHandle* h_bad = openlbm_create_v2(&cfg_bad);
    ok &= require(h_bad == nullptr, "invalid config rejected");
#ifdef _OPENMP
    ok &= require(omp_get_max_threads() == initial_max,
                  "omp_get_max_threads() unchanged after failed openlbm_create_v2(num_threads=1)");
#endif

    // 3. Legacy v0.1 openlbm_create with num_threads=1
    OpenLBMConfig cfg_v1{};
    openlbm_default_config(&cfg_v1, 7, 4);
    cfg_v1.num_threads = 1;
    OpenLBMHandle* h1_v1 = openlbm_create(&cfg_v1);
    ok &= require(h1_v1 != nullptr, "h1_v1 created");
    ok &= require(openlbm_get_num_threads(h1_v1) == 1, "openlbm_get_num_threads(h1_v1) == 1");
#ifdef _OPENMP
    ok &= require(omp_get_max_threads() == initial_max,
                  "omp_get_max_threads() unchanged after openlbm_create(num_threads=1)");
#endif

    // 4. Default num_threads=0 handle reflects current omp_get_max_threads()
    OpenLBMConfigV2 cfg0{};
    ok &= require(openlbm_default_config_v2(&cfg0, sizeof(cfg0), 7, 4) == 0, "default_v2 cfg0");
    cfg0.num_threads = 0;
    OpenLBMHandle* h0 = openlbm_create_v2(&cfg0);
    ok &= require(h0 != nullptr, "h0 created");
#ifdef _OPENMP
    ok &= require(openlbm_get_num_threads(h0) == expected_h4,
                  "h0 (num_threads=0) tracks global omp_get_max_threads()");
#endif

    openlbm_destroy(h0);
    openlbm_destroy(h1_v1);
    openlbm_destroy(h1);
    openlbm_destroy(h4);

#ifdef _OPENMP
    ok &= require(omp_get_max_threads() == initial_max,
                  "omp_get_max_threads() unchanged after destroying all handles");
#endif
    return ok ? 0 : 1;
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-fopenmp",
        f"-I{include_dir}",
        str(cpp_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False, timeout=30)
    assert run.returncode == 0, (
        f"OpenMP isolation C++ harness failed (rc={run.returncode})\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


@pytest.mark.skipif(
    sys.platform != "linux", reason="ELF GOMP_parallel interposition harness requires Linux"
)
def test_openmp_actual_worker_team_sizes_respect_handle_budget(tmp_path: pathlib.Path) -> None:
    """Verify actual OpenMP worker-team sizes across apply, preconditioner, GMRES, and IMEX (N>=4096)."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    lib_path = get_lib().path
    include_dir = pathlib.Path(__file__).resolve().parent.parent / "cpp" / "include"
    cpp_src = tmp_path / "omp_team_size_test.cpp"
    exe_path = tmp_path / "omp_team_size_test"

    cpp_src.write_text(
        r"""
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "openlbm/c_api.hpp"

namespace {

std::atomic<bool> g_recording{false};
std::atomic<int> g_max_observed_team{0};
std::atomic<int> g_parallel_calls{0};

using GompParallelFn = void (*)(void (*)(void*), void*, unsigned, unsigned int);

GompParallelFn resolve_real_gomp_parallel() {
    static GompParallelFn fn =
        reinterpret_cast<GompParallelFn>(dlsym(RTLD_NEXT, "GOMP_parallel"));
    return fn;
}

struct TeamTrampolineArg {
    void (*fn)(void*);
    void* data;
};

void team_trampoline(void* arg) {
    auto* wrap = static_cast<TeamTrampolineArg*>(arg);
#ifdef _OPENMP
    const int actual = omp_get_num_threads();
#else
    const int actual = 1;
#endif
    int cur = g_max_observed_team.load(std::memory_order_relaxed);
    while (actual > cur && !g_max_observed_team.compare_exchange_weak(
                               cur, actual, std::memory_order_relaxed)) {
    }
    wrap->fn(wrap->data);
}

void reset_probe() {
    g_max_observed_team.store(0, std::memory_order_release);
    g_parallel_calls.store(0, std::memory_order_release);
    g_recording.store(true, std::memory_order_release);
}

int finish_probe() {
    g_recording.store(false, std::memory_order_release);
    return g_max_observed_team.load(std::memory_order_acquire);
}

bool require(bool cond, const char* msg, int observed = -1, int expected = -1) {
    if (!cond) {
        if (observed >= 0 || expected >= 0) {
            std::fprintf(stderr, "FAIL: %s (observed=%d, expected=%d)\n", msg, observed, expected);
        } else {
            std::fprintf(stderr, "FAIL: %s\n", msg);
        }
        return false;
    }
    return true;
}

OpenLBMHandle* make_handle(int T, int L, int num_threads) {
    OpenLBMConfigV2 cfg{};
    if (openlbm_default_config_v2(&cfg, sizeof(cfg), T, L) != 0) {
        return nullptr;
    }
    cfg.num_threads = num_threads;
    OpenLBMHandle* h = openlbm_create_v2(&cfg);
    if (!h) {
        return nullptr;
    }
    const int nlat = openlbm_get_nlat(h);
    const int nlon = openlbm_get_nlon(h);
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    const std::size_t n3d = static_cast<std::size_t>(L) * n2d;
    std::vector<double> u(n3d, 10.0);
    std::vector<double> v(n3d, 0.0);
    std::vector<double> T_grid(n3d, 250.0);
    std::vector<double> ps(n2d, 101325.0);
    if (openlbm_set_basic_state_grid(h, u.data(), v.data(), T_grid.data(), ps.data()) != 0) {
        openlbm_destroy(h);
        return nullptr;
    }
    return h;
}

}  // namespace

extern "C" void GOMP_parallel(void (*fn)(void*), void* data, unsigned num_threads,
                              unsigned int flags) {
    GompParallelFn real_fn = resolve_real_gomp_parallel();
    if (!real_fn) {
        std::abort();
    }
    if (g_recording.load(std::memory_order_acquire)) {
        g_parallel_calls.fetch_add(1, std::memory_order_relaxed);
        TeamTrampolineArg wrap{fn, data};
        real_fn(team_trampoline, &wrap, num_threads, flags);
    } else {
        real_fn(fn, data, num_threads, flags);
    }
}

int main() {
#ifndef _OPENMP
    return 77;
#else
    if (!resolve_real_gomp_parallel()) {
        return 77;
    }

    // T=21, L=6 => nmodes=253, state_size=(3*6+1)*253 = 4807 >= 4096 (exercises IMEX vector stages).
    constexpr int T = 21;
    constexpr int L = 6;
    constexpr int caller_threads = 3;

    omp_set_dynamic(0);
    omp_set_num_threads(caller_threads);
    OpenLBMHandle* h_cap = make_handle(7, 4, 999999);
    if (!h_cap) {
        std::fprintf(stderr, "FAIL: could not create h_cap\n");
        return 1;
    }
    const int cap = openlbm_get_num_threads(h_cap);
    openlbm_destroy(h_cap);
    const int thread_limit = omp_get_thread_limit();
    const int effective_cap = (thread_limit > 0) ? std::min(cap, thread_limit) : cap;
    if (effective_cap < 2) {
        return 77;
    }

    const int expected_h2 = std::min(2, effective_cap);
    const int expected_auto = std::min(caller_threads, effective_cap);

    OpenLBMHandle* h1 = make_handle(T, L, 1);
    OpenLBMHandle* h2 = make_handle(T, L, 2);
    OpenLBMHandle* h0 = make_handle(T, L, 0);
    if (!h1 || !h2 || !h0) {
        std::fprintf(stderr, "FAIL: could not create test handles\n");
        openlbm_destroy(h1);
        openlbm_destroy(h2);
        openlbm_destroy(h0);
        return 1;
    }

    const std::size_t N = static_cast<std::size_t>(openlbm_get_state_size(h1));
    bool ok = true;
    ok &= require(N >= 4096, "state_size >= 4096 to exercise IMEX parallel vector stages",
                  static_cast<int>(N), 4096);
    ok &= require(omp_get_max_threads() == caller_threads, "caller omp_get_max_threads() == 3",
                  omp_get_max_threads(), caller_threads);

    std::vector<double> x0(N, 0.0);
    std::vector<double> f(N, 0.0);
    std::vector<double> out(N, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        x0[i] = 1e-6 * static_cast<double>((static_cast<int>(i % 17) - 8));
        f[i] = 1e-9 * static_cast<double>((static_cast<int>(i % 13) - 6));
    }

    auto check_handle = [&](OpenLBMHandle* h, const char* label, int expected_max,
                            bool require_parallel) {
        int max_team = 0;

        reset_probe();
        ok &= require(openlbm_apply_operator(h, x0.data(), out.data()) == 0, label);
        max_team = finish_probe();
        ok &= require(max_team <= expected_max, "apply_operator team <= budget", max_team,
                      expected_max);
        if (require_parallel) {
            ok &= require(max_team == expected_max, "apply_operator team == budget", max_team,
                          expected_max);
        }

        // IMEX with x0 + f and nsteps=2 covers initial L0 scale, step 0 + step>0 predictor, and corrector.
        OpenLBMSolveInfo info{};
        reset_probe();
        ok &= require(openlbm_integrate_spec(h, x0.data(), f.data(), 600.0, 2,
                                             OPENLBM_SCHEME_SEMI_IMPLICIT, out.data(), &info) == 0,
                      label);
        max_team = finish_probe();
        ok &= require(max_team <= expected_max, "IMEX(x0, f) team <= budget", max_team,
                      expected_max);
        if (require_parallel) {
            ok &= require(max_team == expected_max, "IMEX(x0, f) team == budget", max_team,
                          expected_max);
        }

        // IMEX with x0=nullptr, f=nullptr and nsteps=2 covers the unforced IMEX vector branches.
        reset_probe();
        ok &= require(openlbm_integrate_spec(h, nullptr, nullptr, 600.0, 2,
                                             OPENLBM_SCHEME_SEMI_IMPLICIT, out.data(), &info) == 0,
                      label);
        max_team = finish_probe();
        ok &= require(max_team <= expected_max, "IMEX(unforced) team <= budget", max_team,
                      expected_max);
        if (require_parallel) {
            ok &= require(max_team == expected_max, "IMEX(unforced) team == budget", max_team,
                          expected_max);
        }

        // Steady GMRES solve (short max_iter=3) exercises preconditioner, orthogonalizer, scaling, and operator.
        reset_probe();
        ok &= require(openlbm_solve_steady_spec(h, f.data(), out.data(), 1e-12, 3, 3,
                                                OPENLBM_SOLVER_GMRES, &info) == 0,
                      label);
        max_team = finish_probe();
        ok &= require(max_team <= expected_max, "solve_steady(GMRES) team <= budget", max_team,
                      expected_max);
        if (require_parallel) {
            ok &= require(max_team == expected_max, "solve_steady(GMRES) team == budget", max_team,
                          expected_max);
        }
    };

    check_handle(h1, "h1(num_threads=1)", 1, false);
    check_handle(h2, "h2(num_threads=2)", expected_h2, expected_h2 >= 2);
    check_handle(h0, "h0(num_threads=0/auto)", expected_auto, expected_auto >= 2);

    openlbm_destroy(h0);
    openlbm_destroy(h2);
    openlbm_destroy(h1);
    return ok ? 0 : 1;
#endif
}
""",
        encoding="utf-8",
    )

    compile_cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-fopenmp",
        "-rdynamic",
        f"-I{include_dir}",
        str(cpp_src),
        f"-L{lib_path.parent}",
        "-lopenlbm",
        "-ldl",
        f"-Wl,-rpath,{lib_path.parent}",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False, timeout=60)
    if run.returncode == 77:
        pytest.skip("GOMP_parallel interposition or >=2 OpenMP threads unavailable")
    assert run.returncode == 0, (
        f"OpenMP worker-team size harness failed (rc={run.returncode})\n"
        f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )
