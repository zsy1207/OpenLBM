---
name: openlbm
description: Install, run, configure, troubleshoot, and scientifically validate the OpenLBM dry linear baroclinic atmospheric model using its Python or CLI interface. Use for steady or transient responses, Gaussian/sigma-grid data, NetCDF/xarray/GRIB2, legacy LBM comparisons, tangent-linear verification, and reanalysis experiments. Not for lattice Boltzmann CFD or nonlinear weather forecasting.
---

# OpenLBM

Use [zsy1207/OpenLBM](https://github.com/zsy1207/OpenLBM), the C++20/OpenMP dry linear baroclinic model, not similarly named lattice-Boltzmann software. Establish whether the task is a steady perturbation, a time-dependent perturbation, data preparation, or scientific validation. Prefer the smallest real nonzero run that exercises the requested interface; increase resolution only after validating the inputs and result.

## Installation and identity

- Check the actual installed Python package, `openlbm.__version__`, `openlbm.find_library()`, and native `DryLBM(...).version` in the intended environment. Match package and native versions; remove an unintended process-local `OPENLBM_LIB` override rather than loading an arbitrary library.
- Version **0.2.0 is published** on [PyPI](https://pypi.org/project/openlbm/0.2.0/) and [GitHub Releases](https://github.com/zsy1207/OpenLBM/releases/tag/v0.2.0). Verify the requested release/version and platform in the actual registry before installing. A Git tag, source version, passing CI, staged wheel, or recipe PR alone is not a registry publication.
- The [actual 0.2.0 release matrix](https://github.com/zsy1207/OpenLBM/actions/runs/51740918378) passed for x86-64 Linux (manylinux_2_28, glibc ≥ 2.28) and Windows AMD64, ordinary CPython 3.10–3.15. Wheels are `py3-none-<platform>` and install NumPy, netCDF4, xarray and ecCodes by default. Do not infer macOS, ARM, free-threaded Python or older-system compatibility.
- In the intended isolated Python environment: `python -m pip install --only-binary=:all: openlbm==0.2.0`, then `python -m pip check`. For a GitHub Release wheel, verify that release's SHA256SUMS/attestations before installing the exact local wheel. If no matching binary, discuss building the reviewed source on Linux/Windows with C++20, OpenMP and CMake (`python -m pip install .` from a pinned checkout); do not silently compile on a login node.
- A local Linux-64 conda package was tested; [conda-forge recipe PR #36374](https://github.com/conda-forge/staged-recipes/pull/36374) is submitted and publication is pending external review. Do not claim conda-forge installation is available before verifying the channel/version/subdir. A pip-installed wheel in a conda environment is not a conda-forge package. Avoid mixing builds or OpenMP runtimes. The Windows Python-wheel DLL exposes only the opaque C ABI and uses a private static CRT; use the matching standalone CMake development libraries/headers for C++ and rebuild direct C++ consumers when upgrading.

The conventions below were checked against the 0.2.0 source at commit `4c242fa089b709add91a4541aae81d44dfe038be`. For another release, read its matching README/API before using newer options.

## First nonzero calculation

`openlbm info -T 7 -L 5 -j 1` checks basic loading; also exercise the actual operator with nonzero heating:

~~~python
import numpy as np
from openlbm import DryLBM

with DryLBM(truncation=7, nlev=5, num_threads=1) as model:
    lat, lon, sigma = model.lat, model.lon, model.sigma
    dlon = (lon[None, :] - 120 + 180) % 360 - 180
    horizontal = np.exp(-0.5 * (lat[:, None]/10)**2 - 0.5*(dlon/25)**2)
    heating = (2/86400) * np.sin(np.pi*sigma)[:,None,None] * horizontal[None,:,:]

    result = model.solve_steady(forcing_T=heating, tol=1e-8,
                                max_iter=300, restart=40)
    info = result["info"]
    assert info.converged and info.rel_residual < 1e-8
    fields = ("u", "v", "T", "ps", "vor", "div")
    assert all(np.isfinite(result[k]).all() for k in fields)
    assert np.linalg.norm(result["T"]) > 0

    transient = model.integrate(forcing_T=heating, dt=900, nsteps=4)
    assert transient["info"].converged
    assert all(np.isfinite(transient[k]).all() for k in fields)
    assert np.linalg.norm(transient["T"]) > 0
    print(model.version, info.rel_residual, transient["info"].rel_residual)
~~~

The transient's `converged` reports finite successful integration, not attainment of steady state. Save a response only to a user-chosen new output path, e.g. `model.to_netcdf(path, result)`; `model.to_netcdf(path)` instead saves the actual basic state. Never use a perturbation file as an absolute atmospheric basic state.

## Inputs and numerical conventions

- All 3-D grid arrays have shape `(nlev, nlat, nlon)`; surface pressure is `(nlat, nlon)`. Use actual `model.sigma`, `model.sigma_half`, `model.lat`, `model.lon` and verify named dimensions/ordering, not shape alone. Sigma is dimensionless, within (0,1), with strictly bracketed half levels extending to 0 and 1. Use Gaussian geographic latitudes and uniform periodic longitudes. Prefer automatic quadratic-dealiased grids. A manually chosen dealiased grid should satisfy `2*nlat >= 3*T+1`, `nlon >= 3*T+1`; the API also accepts smaller even `nlat >= T+1` and power-of-two `nlon >= 2*T+2` grids that need not dealiase.
- Basic state `model.set_basic_state(u=...,v=...,T=...,ps=...)`: absolute fields, geographic winds in m/s, temperature K, true local surface pressure in Pa (use physically meaningful Ps ≥1 Pa for the raw log-pressure operator). Raw grid values are preserved by default; use `spectral_truncate=True` only as an explicit scientific choice and record the resulting changed effective state. Inspect `model.get_basic_state()` after loading.
- Forcings are explicit tendencies `forcing_vor`, `forcing_div` (s^-2), `forcing_T` (K/s; K/day ÷ 86400), `forcing_ps` (Pa/s). The default pressure flag divides by local basic Ps; if prescribing dln(Ps)/dt in s^-1 use `forcing_ps_is_pa=False`. Grid APIs remove the Gaussian area mean of vorticity and divergence (non-negligible means raise a warning); explicit spectral callers must respect those zero modes. Humidity `q`, bare state variables, hPa, degrees C, masks/fill values, and geographic/rotated wind distinctions are not interchangeable with these SI tendencies.
- Native spectral pressure is perturbation `pi = delta_ps / psbar` (linearized log-pressure). `state_grid_to_spec(...,ps=...,ps_is_pa=True)` packs Pa perturbation or tendency by dividing by basic Ps; false means already pi or its rate. `state_spec_to_grid(x)["ps"]` is the **linear** Pa anomaly `psbar*pi`, not absolute Ps and not `psbar*expm1(pi)`. Use `apply_operator(x)` for the physical spectral tendency; steady solves satisfy `L(x)+f=0`. See the version-matched [equations](https://github.com/zsy1207/OpenLBM/blob/v0.2.0/docs/equations.md).
- Fresh 0.2.0 uses Simmons–Burridge vertical discretization, shifted momentum hyperdiffusion, and energy-scaled steady residual norm. Legacy midpoint, legacy unshifted momentum diffusion, and unscaled residual norm are distinct compatibility choices, not a guarantee of legacy-model equivalence. Damping rates are s^-1, e-folding times seconds. Record the actual choices, explicit damping profiles and physical constants; ordinary Python constructor does not expose every sized C-v2 physical constant.

## Solve, load, export and interpret

- For native input files, use `DryLBM.from_netcdf(path, ...)`, `from_grib`, or `from_xarray(ds,...)`; verify units, masks, grid and sigma. Read the forcing using `model.read_forcing(path)` and then `model.solve_steady(**forcing,...)` or `model.integrate(**forcing,...)`. Low-level `read_netcdf` / `read_grib` return data mappings, not a model. Use `orient_fields` on a supported data mapping, not as an arbitrary regridder. Select one coherent time/member/snapshot, explicitly rotate winds and interpolate/regrid non-native data **before** loading. `openlbm convert` handles supported SI unit/file conversion, not pressure/hybrid-to-sigma or arbitrary horizontal regridding.
- NetCDF/xarray preserve model truncation, half interfaces, vertical and momentum diffusion metadata; explicit configuration/damping still needs a run manifest. GRIB2 stores quantized full sigma but drops these configuration choices; pass the required `truncation`, `sigma_half`, `vertical_scheme`, `hdiff_momentum_mode` explicitly on import or prefer NetCDF/xarray. Missing older vertical/momentum metadata reloads legacy defaults; do not silently mix defaults.
- CLI: `openlbm info`, `solve`, `integrate`, `convert`. Example with prepared native files: `openlbm solve -T 21 -j 1 --basic-state basic.nc --forcing forcing.nc --output response.nc --tol 1e-8`. Do not pass `-L` with `--basic-state`; levels come from that file. Fresh models without a basic-state file may use `-T/-L`. Integrate uses `--dt`, `--nsteps`, `--scheme semi_implicit|rk4`. Check the exit code and residual diagnostics, not file existence: a nonconverged steady solve can write a diagnostic response and exit 2; `--allow-nonconverged` overrides that exit code only, not physics. Nonfinite integration exits 2 without overwriting output.
- Require physical `info.converged` and `info.rel_residual <= tol` for a steady result. `pinned_converged` alone is insufficient (e.g. undamped mean log-pressure incompatibility); investigate mass/forcing compatibility rather than silently adding pressure damping or relaxing tolerance. `compute_residual_diagnostics(f_spec,x_spec)` provides physical diagnostics. Transient success is a finite trajectory; record trailing true tendency, timestep convergence, amplitudes, and physical pressure support. Do not confuse the transient raw residual with an energy-scaled steady convergence test.
- Set explicit thread counts within the actual allocated CPUs. Start tiny, measure memory/time, then scale. Native T and levels are capped at 256, explicit latitudes at 1024 and longitudes at 2048; file-model defaults T/L ≤128, I/O default 512 MiB and GRIB default 100,000 messages. These bounds are not available-RAM guarantees. Non-resting preconditioner `precond_max_bytes` defaults to 1 GiB and **does not cap total RSS**, candidate rebuilds, baseline/scratch, or GMRES's separate memory cap. `OPENLBM_SCHUR_CUTOFF` controls dense cutoff before `set_basic_state()`; reduced cutoff/budget may increase iterations. Use a real scheduler allocation for cluster computation and preserve honest resource limits.

## Scientific tasks and evidence

For strictly dry legacy comparison, independent dry nonlinear finite differences, ERA5/Fu reproduction, or fixed-pressure diagnostics, read [research workflows](references/research-workflows.md) and its linked version-matched repository protocols. Use only legitimately supplied/acquired data; preserve original rights and privacy. Historical references containing nonzero basic water are excluded; do not treat heating-only forcing as proof of a dry old state. Require fresh actual dry evidence before any old-model comparison. Report exact source/native/input hashes, effective configuration, diagnostics, units, weighting/masks, and limitations. Do not claim that one finite trajectory, published figure pattern, or CI pass proves physics equivalence or a complete reproduction.
