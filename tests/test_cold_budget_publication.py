"""Test that a cold budget update cannot be lost to the first lazy reader."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import openlbm
import pytest
from _native_helpers import run_native_binary

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cold_budget_commit_and_lazy_publication_are_serialized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Force the lazy-reader interleaving at the setter's publication mutex."""
    if sys.platform != "linux":
        pytest.skip("deterministic pthread interposition fixture is Linux-only")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")
    monkeypatch.delenv("OPENLBM_SCHUR_CUTOFF", raising=False)

    # This separate TU intercepts only the armed writer's first mutex unlock.
    # No production test hooks, sleeps, compiler instrumentation or timing
    # criteria: the reader completes while the writer is paused at the boundary.
    hook = r"""
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <pthread.h>
#include <thread>

thread_local bool armed = false;
std::atomic<int> gate{0};

extern "C" int pthread_mutex_unlock(pthread_mutex_t* mutex) noexcept {
    using Unlock = int (*)(pthread_mutex_t*);
    static const auto real =
        reinterpret_cast<Unlock>(dlsym(RTLD_NEXT, "pthread_mutex_unlock"));
    if (!real) std::abort();
    const int rc = real(mutex);
    if (armed && rc == 0) {
        armed = false;
        gate.store(1, std::memory_order_release);
        while (gate.load(std::memory_order_acquire) != 2) {
            std::this_thread::yield();
        }
    }
    return rc;
}
"""
    cpp = r"""
#include "openlbm/operator.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <thread>

extern thread_local bool armed;
extern std::atomic<int> gate;

bool same(const openlbm::State& a, const openlbm::State& b) {
    return std::memcmp(a.data.data(), b.data.data(), a.size() * sizeof(double)) == 0;
}

int main() {
    constexpr std::size_t low_budget = std::size_t{2} << 20;
    constexpr std::size_t high_budget = std::size_t{64} << 20;
    auto cfg = openlbm::Config::make_default(21, 10);
    cfg.num_threads = 1;
    cfg.precond_max_bytes = low_budget;
    const auto grid = openlbm::Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius, cfg.omega,
        cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref, cfg.sigma_half.data(), cfg.vertical_scheme);
    openlbm::SpectralTransform spec(grid);
    openlbm::BasicState bs;
    bs.allocate_3d(grid);
    bs.T0 = openlbm::default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * grid.nlon;
    for (int k = 0; k < grid.nlev; ++k) {
        for (int j = 0; j < grid.nlat; ++j) {
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            for (int i = 0; i < grid.nlon; ++i) {
                const auto idx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * grid.nlon + i;
                const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
                bs.u[idx] = 12.0 * c * c * (1.0 + 0.1 * std::cos(lon));
                bs.T[idx] = bs.T0[static_cast<std::size_t>(k)] + 7.0 * c * c;
                bs.abs_vor[idx] = grid.coriolis[static_cast<std::size_t>(j)];
            }
        }
    }
    openlbm::State r(grid), low_ref(grid), high_ref(grid), first(grid), after(grid);
    for (std::size_t i = 0; i < r.size(); ++i) {
        r.data[i] = 1e-7 * std::sin(0.17 * static_cast<double>(i + 1));
    }
    auto high_cfg = cfg;
    high_cfg.precond_max_bytes = high_budget;
    openlbm::LinearOperator low(grid, spec, cfg), high(grid, spec, high_cfg);
    low.set_basic_state(bs);
    high.set_basic_state(bs);
    low.apply_preconditioner(r, low_ref);
    high.apply_preconditioner(r, high_ref);
    if (same(low_ref, high_ref)) {
        std::cerr << "Fixture needs distinct preconditioner budgets\n";
        return 1;
    }

    // The target operator deliberately has no initialized preconditioner.
    openlbm::LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);
    std::atomic<bool> writer_done{false};
    std::atomic<bool> writer_error{false};
    std::thread writer([&] {
        armed = true;
        try {
            op.set_precond_max_bytes(high_budget);
        } catch (...) {
            writer_error = true;
        }
        armed = false;
        writer_done = true;
    });
    while (gate.load(std::memory_order_acquire) != 1 && !writer_done) {
        std::this_thread::yield();
    }
    if (gate.load(std::memory_order_acquire) != 1) {
        writer.join();
        std::cerr << "Missing intercepted publication boundary\n";
        return 1;
    }

    // On the buggy implementation, this cold reader built the old-budget
    // tables after the cold-state check but before the budget write.
    bool reader_error = false;
    try {
        op.apply_preconditioner(r, first);
    } catch (...) {
        reader_error = true;
    }
    gate.store(2, std::memory_order_release);
    writer.join();
    if (reader_error || writer_error ||
        (!same(first, low_ref) && !same(first, high_ref))) {
        std::cerr << "Reader or writer failed at publication boundary\n";
        return 1;
    }

    // Once the writer has returned, both this and any idempotent repeat
    // must use the requested high-budget tables, not the stale low ones.
    op.apply_preconditioner(r, after);
    if (!same(after, high_ref)) {
        std::cerr << "Completed cold budget request was lost to lazy publication\n";
        return 1;
    }
    op.set_precond_max_bytes(high_budget);
    op.apply_preconditioner(r, after);
    if (!same(after, high_ref)) {
        std::cerr << "Idempotent repeat did not preserve the high budget\n";
        return 1;
    }
    std::cout << "Cold budget publication retained the completed request.\n";
    return 0;
}
"""
    source = tmp_path / "cold_budget_publication.cpp"
    hook_source = tmp_path / "cold_budget_unlock_hook.cpp"
    source.write_text(cpp, encoding="utf-8")
    hook_source.write_text(hook, encoding="utf-8")
    exe = tmp_path / "cold_budget_publication"
    lib = openlbm.find_library().resolve()
    command = [
        cxx,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{REPO_ROOT / 'cpp' / 'include'}",
        str(source),
        str(hook_source),
        f"-L{lib.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib.parent}",
        "-ldl",
        "-o",
        str(exe),
    ]
    comp = subprocess.run(command, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, f"Native fixture compilation failed:\n{comp.stderr}"
    result = run_native_binary(exe)
    assert result.returncode == 0, f"Native publication fixture failed:\n{result.stderr}"
    assert "Cold budget publication retained the completed request." in result.stdout
