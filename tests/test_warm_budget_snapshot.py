"""Exercise immutable zonal-preconditioner snapshots across warm budget changes."""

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


@pytest.mark.parametrize("simd", ["auto", "sse2"])
def test_warm_budget_changes_publish_complete_native_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, simd: str
) -> None:
    """Each concurrent direct preconditioner result must match one complete budget snapshot."""
    if sys.platform != "linux":
        pytest.skip("downstream C++20 fixture requires the Linux shared-library toolchain")
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    monkeypatch.delenv("OPENLBM_SCHUR_CUTOFF", raising=False)
    monkeypatch.setenv("OPENLBM_SIMD", simd)

    cpp = r"""
#include "openlbm/operator.hpp"

#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <iostream>
#include <thread>

bool same(const openlbm::State& left, const openlbm::State& right) {
    return left.data.size() == right.data.size() &&
           std::memcmp(left.data.data(), right.data.data(),
                       left.data.size() * sizeof(double)) == 0;
}

int main() {
    constexpr std::size_t high_budget = std::size_t{64} << 20;
    constexpr std::size_t low_budget = std::size_t{2} << 20;
    constexpr int rounds = 12;
    auto cfg = openlbm::Config::make_default(21, 10);
    cfg.num_threads = 1;
    cfg.precond_max_bytes = high_budget;
    const auto grid = openlbm::Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius, cfg.omega,
        cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme);
    openlbm::SpectralTransform spec(grid);

    openlbm::BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = openlbm::default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    const std::size_t n2d = static_cast<std::size_t>(grid.nlat) * grid.nlon;
    bs.ps.assign(n2d, grid.p_ref);
    for (int k = 0; k < grid.nlev; ++k) {
        for (int j = 0; j < grid.nlat; ++j) {
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            for (int i = 0; i < grid.nlon; ++i) {
                const auto idx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * grid.nlon + i;
                const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
                bs.u[idx] = 12.0 * c * c * (1.0 + 0.1 * std::cos(lon));
                bs.T[idx] = bs.T0[static_cast<std::size_t>(k)] + 6.0 * c * c;
            }
        }
    }
    openlbm::State rhs(grid);
    for (std::size_t i = 0; i < rhs.data.size(); ++i) {
        rhs.data[i] = 1e-6 * std::sin(0.13 * static_cast<double>(i + 1));
    }

    // Independent fresh references for each budget, not results from an in-place rebuild.
    auto reduced = cfg;
    reduced.precond_max_bytes = low_budget;
    openlbm::LinearOperator high(grid, spec, cfg), low(grid, spec, reduced);
    high.set_basic_state(bs);
    low.set_basic_state(bs);
    openlbm::State high_ref(grid), low_ref(grid);
    high.apply_preconditioner(rhs, high_ref);
    low.apply_preconditioner(rhs, low_ref);
    if (same(high_ref, low_ref) || high.memory_bytes() <= low.memory_bytes()) {
        std::cerr << "Fixture must exercise distinct preconditioner cutoffs\n";
        return 1;
    }

    openlbm::LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs);
    openlbm::State initial(grid), first(grid), second(grid);
    op.apply_preconditioner(rhs, initial);
    if (!same(initial, high_ref)) {
        std::cerr << "Initial warm snapshot differs from fresh reference\n";
        return 1;
    }

    std::atomic<int> failures{0};
    std::atomic<int> checks{0};
    std::barrier rendezvous(3);
    auto reader = [&](openlbm::State& result) {
        for (int round = 0; round < rounds; ++round) {
            rendezvous.arrive_and_wait();
            try {
                op.apply_preconditioner(rhs, result);
                if ((!same(result, high_ref) && !same(result, low_ref)) ||
                    op.memory_bytes() == 0) {
                    ++failures;
                }
                ++checks;
            } catch (...) {
                ++failures;
            }
            rendezvous.arrive_and_wait();
        }
    };
    std::thread one(reader, std::ref(first));
    std::thread two(reader, std::ref(second));
    // Rendezvous before and after every change. No sleeps, minimum overlap time,
    // observed old/new ordering or particular allocator/RSS behavior is required.
    for (int round = 0; round < rounds; ++round) {
        rendezvous.arrive_and_wait();
        try {
            op.set_precond_max_bytes((round % 2 == 0) ? low_budget : high_budget);
        } catch (...) {
            ++failures;
        }
        rendezvous.arrive_and_wait();
    }
    one.join();
    two.join();

    op.apply_preconditioner(rhs, initial);
    if (failures != 0 || checks != 2 * rounds || !same(initial, high_ref)) {
        std::cerr << "Incomplete budget snapshot or failed final state: failures=" << failures
                  << ", checks=" << checks << "\n";
        return 1;
    }
    std::cout << "All 24 warm budget snapshots matched complete references.\n";
    return 0;
}
"""
    cpp_path = tmp_path / "warm_budget_snapshots.cpp"
    cpp_path.write_text(cpp, encoding="utf-8")
    exe = tmp_path / "warm_budget_snapshots"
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
        str(cpp_path),
        f"-L{lib.parent}",
        "-lopenlbm",
        f"-Wl,-rpath,{lib.parent}",
        "-o",
        str(exe),
    ]
    compiled = subprocess.run(command, check=False, capture_output=True, text=True)
    assert compiled.returncode == 0, f"Native fixture compilation failed:\n{compiled.stderr}"

    result = run_native_binary(exe)
    assert result.returncode == 0, f"Native fixture failed:\n{result.stdout}\n{result.stderr}"
    assert "All 24 warm budget snapshots matched complete references." in result.stdout
