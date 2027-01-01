"""Compare two OpenLBM builds with identical inputs and strict FP64 checks.

From the repository root, save the old library before rebuilding and run

    python benchmarks/compare_kernels.py old.so build/libopenlbm.so --threads 1 --samples

Use the same CPU, compiler flags and SIMD policy for both builds. Timings
exclude model construction, setting the basic state, and the independent
residual check. Use --tasks steady-cold steady to measure both the first
solve on a new handle and repeated solves reusing the preconditioner.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from benchmark_openlbm import _apply_basic_state
from openlbm import DryLBM, SolveInfo
from synthetic_atmosphere import make_gill_heating

Output = np.ndarray | tuple[np.ndarray, SolveInfo]
TASKS = ("apply", "integrate", "rk4", "steady", "steady-cold")


def _check(
    result: Output, model: DryLBM, forcing: np.ndarray | None
) -> tuple[bytes, SolveInfo | None]:
    state, info = result if isinstance(result, tuple) else (result, None)
    if (
        state.dtype != np.float64
        or state.shape != (model.state_size,)
        or not np.isfinite(state).all()
    ):
        raise ValueError("Expected a finite FP64 spectral state")
    if info is not None:
        if not info.converged or not np.isfinite([info.rel_residual, info.abs_residual]).all():
            raise ValueError(f"Invalid solver diagnostics {info}")
        if forcing is not None:
            residual = np.linalg.norm(model.apply_operator(state) + forcing)
            relative = residual / np.linalg.norm(forcing)
            if not relative < 1e-9 or not np.isclose(
                relative, info.rel_residual, rtol=1e-11, atol=0
            ):
                raise ValueError(f"Unexpected unscaled steady residual {relative} for {info}")
        info = replace(info, elapsed_sec=0.0)
    return state.tobytes(), info


def compare(
    models: tuple[DryLBM, DryLBM],
    run: Callable[[DryLBM], Output],
    repeats: int,
    batch: int = 1,
    *,
    forcing: np.ndarray | None = None,
    fresh: Callable[[int], AbstractContextManager[DryLBM]] | None = None,
    samples: bool = False,
) -> dict[str, Any]:
    """Alternate order and check the last result of each batch outside the timer."""
    timings: tuple[list[float], list[float]] = ([], [])
    reference = None
    for iteration in range(repeats + 1):
        for index in (0, 1) if iteration % 2 == 0 else (1, 0):
            with fresh(index) if fresh else nullcontext(models[index]) as model:
                start = time.perf_counter_ns()
                for _ in range(batch):
                    result = run(model)
                elapsed = time.perf_counter_ns() - start
                observed = _check(result, model, forcing)
                if reference is None:
                    reference = observed
                if observed != reference:
                    raise ValueError(
                        f"Build {index} changed state or diagnostics on run {iteration}"
                    )
                if iteration:
                    timings[index].append(elapsed / (1e6 * batch))
    old, new = map(median, timings)
    report: dict[str, Any] = {
        "baseline_ms": old,
        "candidate_ms": new,
        "speedup": old / new,
        "paired_speedup": median(a / b for a, b in zip(*timings, strict=True)),
    }
    if samples:
        report["samples_ms"] = dict(zip(("baseline", "candidate"), timings, strict=True))
    if reference and (info := reference[1]) is not None:
        report.update(
            iterations=info.iterations,
            matvecs=info.matvecs,
            rel_residual=info.rel_residual,
            abs_residual=info.abs_residual,
        )
    return report


def run_case(args: argparse.Namespace, truncation: int, mode: str) -> None:
    @contextmanager
    def create(index: int) -> Iterator[DryLBM]:
        with DryLBM(
            truncation=truncation,
            nlev=args.levels,
            pi_damping=1e-6 if mode == "3d" else 0.0,
            num_threads=args.threads,
            lib_path=(args.baseline, args.candidate)[index].resolve(),
        ) as model:
            _apply_basic_state(model, mode)
            yield model

    with create(0) as old, create(1) as new:
        heating = make_gill_heating(old.lat, old.lon, old.sigma)
        forcing = old.state_grid_to_spec(T=heating)
        if new.state_grid_to_spec(T=heating).tobytes() != forcing.tobytes():
            raise ValueError("Grid-to-spectral forcing changed")
        state = np.random.default_rng(42).normal(size=old.state_size) * 1e-7

        def steady(model: DryLBM) -> Output:
            return model.solve_steady_spec(
                forcing, tol=1e-9, max_iter=1200, restart=60, residual_norm="unscaled"
            )

        runs: dict[str, Callable[[DryLBM], Output]] = {
            "apply": lambda m: m.apply_operator(state),
            "integrate": lambda m: m.integrate_spec(f_spec=forcing, dt=1800.0, nsteps=args.steps),
            "rk4": lambda m: m.integrate_spec(
                f_spec=forcing, dt=120.0, nsteps=args.steps, scheme="rk4"
            ),
            "steady": steady,
            "steady-cold": steady,
        }
        result = {
            "case": f"T{truncation}L{args.levels}_{mode}",
            "threads": args.threads,
            "steps": args.steps,
            "repeats": args.repeats,
        }
        for task in args.tasks:
            result[task] = compare(
                (old, new),
                runs[task],
                args.repeats,
                args.batch if task == "apply" else 1,
                forcing=forcing if task.startswith("steady") else None,
                fresh=create if task == "steady-cold" else None,
                samples=args.samples,
            )
        print(json.dumps(result, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--levels", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64, help="Operator calls per timing sample")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["apply", "integrate"])
    parser.add_argument("--steady", action="store_true", help="Also run the warm steady solve")
    parser.add_argument("--samples", action="store_true", help="Include individual timings in JSON")
    parser.add_argument("--truncations", nargs="+", type=int, default=[21, 42])
    parser.add_argument(
        "--modes", nargs="+", choices=["rest", "zonal_jet", "3d"], default=["rest", "3d"]
    )
    args = parser.parse_args()
    if args.baseline.samefile(args.candidate):
        parser.error("Supply two distinct libraries")
    if min(args.threads, args.repeats, args.steps, args.levels, args.batch, *args.truncations) < 1:
        parser.error("Numeric arguments must be positive")
    if args.steady and "steady" not in args.tasks:
        args.tasks.append("steady")
    for truncation in args.truncations:
        for mode in args.modes:
            run_case(args, truncation, mode)


if __name__ == "__main__":
    main()
