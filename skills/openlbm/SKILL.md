---
name: openlbm
description: Run and validate zsy1207/OpenLBM, the strictly dry linear baroclinic atmosphere model. Use for Python/CLI perturbation calculations, native sigma data, reanalysis and historical dry-LBM comparison, not lattice Boltzmann CFD or nonlinear forecasts.
---

# OpenLBM

Use [zsy1207/OpenLBM](https://github.com/zsy1207/OpenLBM). Choose the actual task: strict linear steady/transient, native-sigma data, independent operator verification, or explicit historical dry comparison.

## Start
- Use a verified published version or exact reviewed source/native build, not an arbitrary library or version-like Git label. Check actual registry availability and use the documentation for that exact version; do not confuse a development snapshot or version tag with a published package. For published v1.0.1, use an isolated Python 3.10+ environment on Windows x86-64 or Linux x86-64 with glibc 2.28+. On CentOS 7 and other Linux x86-64 systems with glibc 2.17–2.27 use CPython 3.10–3.12. Run `python -m pip install --only-binary=:all: openlbm==1.0.1` and `python -m pip check`. If it is not yet available, use a verified build of the matching source instead. Check `openlbm.__version__`, `openlbm.find_library()` and `m.version` inside a managed `with DryLBM(...) as m:` session. Do not claim conda publication before verifying it.
- `openlbm info -T 7 -L 5 -j 1` checks loading. Then run a nonzero calculation. Example:

~~~python
import numpy as np
from openlbm import DryLBM

with DryLBM(truncation=7, nlev=5, num_threads=1) as m:
    dx = (m.lon[None, :] - 120 + 180) % 360 - 180
    q = (2 / 86400) * np.sin(np.pi * m.sigma)[:, None, None] * np.exp(
        -0.5 * (m.lat[:, None] / 10)**2 - 0.5 * (dx / 25)**2
    )[None, :, :]
    r = m.solve_steady(forcing_T=q, tol=1e-8, max_iter=300, restart=40)
    assert r["info"].converged and r["info"].rel_residual <= 1e-8
    assert np.isfinite(r["T"]).all() and np.linalg.norm(r["T"]) > 0
~~~

## Never mix physical conventions
- Fresh modern `DryLBM`: dry strict-linear Simmons–Burridge + shifted momentum diffusion; default steady residual is energy-scaled. Historical AS + historical_shifted are optional spatial choices; historical `LegacyTintgrDry` finite-step compatibility (including explicitly optional dry KE) and experimental `LegacyAIMDry` are separate. Their residuals/outputs do not establish default or old-model agreement. `--profile classic` in the reanalysis example changes damping only.
- Native basic arrays: absolute geographic u/v m/s, T K, local true Ps Pa, matching Gaussian lat/lon and full/half sigma axes. No humidity, MSLP, pressure-level arrays or masked underground points. Heating is K/s (K/day ÷ 86400); forcing pressure is Pa/s unless explicitly packed as pi rate.
- Packed pressure is dimensionless pi (linear log-Ps perturbation); default physical response is Ps_basic*pi in Pa, not full pressure. Historical integrator diagnoses Ps_basic*expm1(pi) at each sample before averaging. Never substitute one for the other.
- Read back the actual configuration, damping and projection. Current source exposes complete six-SI-value `physical_constants` mapping via `DryLBM`, but older version APIs differ; saved fields alone do not persist all options. Older file metadata may imply v0.1 spatial defaults: never silently assume fresh-model defaults.

## Run and verify
- With native inputs: `openlbm solve -T 21 -j 1 --basic-state basic.nc --forcing forcing.nc --output response.nc --tol 1e-8`; levels come from the file. For Python, `DryLBM.from_netcdf(...)` then `m.read_forcing(path)` and `m.solve_steady(**forcing,...)` or `m.integrate(**forcing,dt=...,nsteps=...)`. Read the matching README for additional modes. No silent regrid/interpolation by file loaders.
- Steady: require physical convergence and tolerance, not only pinned residual or file existence; preserve failures. Transient: finite state is not steady or physical validity. Check amplitudes, actual residual, change with elapsed time and dt. Report units and provenance. Set allocated thread count, measure real peak RSS/time, not just solver workspace.
- For research validation and the reproducible ERA5/Fu checklist, read [research workflows](references/research-workflows.md) with the matching reviewed repository checkout (examples/validation need not be installed by the wheel). Four actual fixed dry TINTGR comparisons of U/V/T/Ps passed on [development snapshot 53b7](../../docs/scientific-validation-53b7.md), not a final-release receipt. For optional old-procedure daily W (Pa/s), Z (m), psi/chi (m²/s), use `LegacyTintgrDry.days(..., diagnostics=True)` and retain its separate two-slot potential clock; compare diagnostics only against definition- and sampling-matched evidence. This is not general modern-default or old-steady-AIM equivalence; published-pattern/Fu replication is not exact. Do not substitute a new-v-new or synthetic test for historical accuracy.
