# Explicit historical dry time integration (experimental)

The usual research model remains **strict dry linear**. Its default
Simmons–Burridge vertical scheme, shifted horizontal momentum damping,
modern time integrators and steady linear solvers are unchanged. The
optional `LegacyTintgrDry` class composes independently validated dry
historical time and spatial mechanisms; it is not a steady solver, does
not use any humidity state, and has passed two [measured fixed-case historical
dry comparisons](../examples/legacy_comparison/measured-historical-dry-e0355b10.md)
on the tested development snapshot. These results do not establish all-step
trajectory agreement, old steady-state agreement, or general equivalence.

## Configure a fixed dry experiment explicitly

Use a current native library supporting all required features: `ARAKAWA_SUAREZ`
vertical coordinates, actual `HISTORICAL_SHIFTED` momentum normalization,
and the selected fixed grid, with zero direct log-pressure damping. The
optional `transient_only=True` model avoids constructing steady-only
preconditioners; it does not change the physical operator. A model already
configured with the modern `SHIFTED` option is rejected rather than applying
an undocumented second momentum correction.

The Python `physical_constants` mapping, when supplied, must contain all six
finite scalar fields `radius`, `omega`, `gravity`, `r_gas`, `cp`, and
`p_ref` in SI. All are positive except rotation `omega`, which may be zero
or negative. Omit the mapping to use the loaded native library's actual
constructor defaults. `get_physical_config()` returns a detached dict of
the resolved successful construction values, including horizontal
diffusion order/timescale/mode, vertical scheme, direct log-pressure
damping, and transient-only mode. It is not a complete physical run
manifest or a direct C getter for individual constants. Do not modify
the model's private handle or public cached axes; the integrator checks
actual native geometry at construction and rejects changed geometry or
a subsequent successful basic-state-set/projection revision. Close or
reconfigure the model only after ending the trajectory.

Basic-state snapshots are not full experiment configurations. Save
`get_physical_config()`, actual damping-profile readback, full sigma
interfaces/native axes, projection choice, source and binary hashes, and
forcing/initial-data hashes separately. NetCDF4 and xarray basic-state exports
(`to_netcdf()` / `to_xarray()`) persist supported vertical-grid, damping, and
custom `physical_constants` (`physical_constants_*`) metadata so
`DryLBM.from_netcdf()` and `DryLBM.from_xarray()` restore them automatically
(explicit keyword arguments still override persisted attributes), while runtime
policies such as `transient_only` and TINTGR history are not persisted and must
still be supplied explicitly. By contrast, GRIB2 exports (`to_grib()`) store
only full-level `sigma` values and omit vertical-grid, damping/hyper-diffusion,
and custom `physical_constants` metadata (emitting a `UserWarning` when
non-default settings or custom constants are exported). When reopening a
GRIB2 basic state—or overriding persisted NetCDF4/xarray metadata—retain the
six constants separately from other configuration keys and pass them explicitly:

```python
config = model.get_physical_config()
constants = {name: config[name] for name in ("radius", "omega", "gravity", "r_gas", "cp", "p_ref")}
# NetCDF4/xarray exports persist custom physical_constants automatically:
#   model.to_netcdf("basic_state.nc")
#   DryLBM.from_netcdf("basic_state.nc", transient_only=True)
# GRIB2 omits vertical-grid, damping, and custom physical_constants metadata;
# supply physical_constants=constants (plus vertical/damping and transient policy)
# explicitly when loading with DryLBM.from_grib(...).
```

Retain the full run configuration and two-level checkpoint separately.

A small synthetic example (no old data):

```python
import numpy as np
from openlbm import DryLBM
from openlbm.legacy_tintgr import LegacyTintgrDry

with DryLBM(
    truncation=3,
    nlev=3,
    vertical_scheme="arakawa_suarez",
    hdiff_momentum_mode="historical_shifted",
    hdiff_order=2,
    hdiff_efold_sec=7200.0,
    pi_damping=0.0,
    transient_only=True,
    num_threads=1,
) as model:
    model.set_basic_state_rest(
        T0_profile=220.0 + 70.0 * model.sigma, ps0=100_000.0
    )
    phi = np.deg2rad(model.lat)[None, :, None]
    lam = np.deg2rad(model.lon)[None, None, :]
    # Constant dry thermal forcing in K/s, in native sigma/lat/lon order.
    heating = 1e-5 * model.sigma[:, None, None] * np.cos(phi)**2 * np.cos(2*lam)
    f = model.state_grid_to_spec(T=heating)
    historical = LegacyTintgrDry(
        model, dt=1200, f_spec=f,
        historic_ke=True,
        vor_tau_days=1000.0,
        div_tau_days=1000.0,
        temperature_tau_days=1000.0,
    )
    first = next(historical.days(total_days=1))
    assert first.sample_count == 71
    assert first.duration_seconds == 85200
    assert first.ps.shape == (model.nlat, model.nlon)  # canonical Pa alias for ps_Pa
    # Safely continue from BOTH time levels and prior physical pressure.
    saved = historical.checkpoint(first.terminal_history)
    resumed = historical.restore(saved)
    second = next(historical.days(total_days=2, history=resumed))
    assert second.sample_count == 72
    assert second.duration_seconds == 86400
```

*(v1.0.0)*: `dt`, `f_spec`, and `history` are the canonical parameter
names (`delta` and `state` remain accepted as backward-compatible aliases emitting
`DeprecationWarning`). `LegacyDryDay` exposes canonical `.ps` (and `.to_grid_dict()`
returning `{'u', 'v', 'T', 'ps'}` by default) alongside `.ps_Pa`; across the legacy AIM
grid-response mappings (`LegacyAIMDry.grid_response`), `'ps'` is canonical and
`'ps_Pa'` is deprecated.

The forcing is copied, must be constant in time and use real packed dry
state ordering and physical model tendency units: vorticity/divergence
s⁻², temperature K/s, and dimensionless log-pressure tendency s⁻¹.
Global-mean wind coefficients must be zero. This experimental class
starts from zero perturbations, as in the verified forcing-only
bootstrap. Nonzero direct pressure forcing is deliberately not yet
supported by this compatibility entry point; the lower-level
`LegacyTwoLevelTime` remains available for separately tested
time-mechanism studies.

## Full dry historical daily outputs (opt-in)

Inside the managed model session above:

```python
day = next(historical.days(total_days=1, diagnostics=True))
fields = day.to_grid_dict()
assert set(fields) == {"u", "v", "T", "ps", "psi", "chi", "W", "Z"}
model.to_netcdf("daily_full.nc", fields)
```

The extra fields are on the model's native Gaussian grid and user sigma
order. They are **diagnostic perturbations**, not additional prognostic
variables and not a moist extension. Ordinary dry operators, solvers and
the default four-field historical daily output are unchanged.

| field | units | historical observation convention |
| --- | --- | --- |
| `psi` | m²/s | streamfunction, inverse horizontal Laplacian of vorticity, zero global mode |
| `chi` | m²/s | velocity potential, inverse horizontal Laplacian of divergence, zero global mode |
| `W` | Pa/s | full-level pressure velocity perturbation, old OMGF (multiply its hPa/s by 100); negative pressure-velocity anomaly signifies anomalous ascent |
| `Z` | m | hydrostatic geopotential height perturbation at native sigma, zero lower-boundary height |

The old simultaneous spectral potential diagnostics were emitted for both
GA (current) **and** GB (retained filtered previous) within each nominal
step. The daily streamfunction and potential are the inverse Laplacian of
the mean of these two slots. Each accepted sample contributes twice to the
potential numerator and normalization, so
`day.psi_chi_sample_count == 2 * day.sample_count` and
`day.psi_chi_duration_seconds == 2 * day.duration_seconds`; the latter is
an averaging weight, not model elapsed time. W and Z use current GA only,
like u/v/T/physical Ps. Exclude the zero-weight initial sample and the
terminal clock as before: 71/72 GA samples and 142/144 potential
contributions at 20-minute steps. Terminal GA/GB checkpoint fields are
not old terminal W/Z/psi/chi observations.

For W, reorder the sigma geometry to surface-first for this explanation.
Let $A'=\mathbf{v}'\cdot\nabla\ln\bar{p}_s+
\bar{\mathbf{v}}\cdot\nabla\pi'$ and
$A_0=\bar{\mathbf{v}}\cdot\nabla\ln\bar{p}_s$, with $D'$ and
$D_0$ the spherical divergence. Define the full-level coefficient for
either pair $(A,D)$ as

```math
C_k = \sigma_k A_k - \sum_{j>k}\Delta\sigma_j(D_j+A_j)
      -(\sigma_k-h_{k+1})(D_k+A_k).
```

Then $W'_k=\bar p_s C'_k+\delta p_s C_{0,k}$, in Pa/s. This is
the old full-level pressure velocity, **not** the AS thermodynamic
mass-adjoint $\omega/p$ matrix, nor geometrical vertical velocity in
m/s. The background is fixed; each accepted current physical anomaly
$\delta p_s$ is separately stored/accumulated, and
$\pi'=\log(1+\delta p_s/\bar p_s)$ is evaluated **at each accepted
sample before averaging**. The remaining diagnostic is linear in mean
winds/divergence, mean log pressure and mean physical pressure separately:
evaluate the spherical derivatives and vertical sum once per day. In
general $\langle\log(1+\delta p_s/\bar p_s)\rangle$ is not the log
of the daily mean physical pressure. Do not reconstruct old W from a
four-field daily archive alone. Z follows the native verified AS
hydrostatic matrix $Z'=GT'/g$; a constant lower-surface height is zero
in this perturbation diagnostic, and no surface-pressure correction is
added.

Use `model.to_netcdf`, `model.to_xarray`, or `model.to_grib` with this
mapping. Retain the day index, nominal midpoint, both sample counts
and both normalization durations separately: the plain grid dictionary
contains arrays, not the observation clock. GRIB2 writes the standard streamfunction, velocity-potential,
pressure-velocity and geopotential-height-anomaly parameters. The height
values retain the configured model gravity (no silent conversion to
standard gravity); GRIB geopotential metre (gpm) labels and missing
configuration metadata must not be mistaken for a different numerical
convention. Prefer NetCDF/xarray for preserving the actual model constants.
The optional disk-backed `write_daily_npz(..., diagnostics=True)` collector and the June 2022 recipe
use unit-explicit archive member names `psi_m2_s`, `chi_m2_s`,
`w_Pa_s`, and `z_m`. Publication claims require separate actual old
eight-field validation; these equations alone do not certify agreement.

## What the optional method changes

- The fast hydrostatic/thermodynamic split uses the independently derived
  AS Exner-coordinate coefficients, native verified geometry and exact
  layer thickness. The reference thermal profile is the unweighted
  arithmetic raw basic-state mean **including the repeated first
  longitude** in the mean only. Actual transforms retain unique native
  Gaussian longitude coordinates. Nonuniform thermal damping uses the
  historical row-weighted midpoint relation (see
  [separate time mechanism](legacy-two-level-time.md)), not the ordinary
  simultaneous modern midpoint.
- Native historical shifted horizontal diffusion uses the shifted degree
  numerator and unshifted high-degree denominator. No additional
  numerical correction is applied by the Python integrator.
- `historic_ke=True` explicitly includes the historically retained
  additional dry quadratic perturbation kinetic-energy contribution to
  divergence, `-laplacian((u'²+v'²)/2)`. It does not alter
  `DryLBM.apply_operator` or its strict linear steady solvers.
  `historic_ke=False` is a deliberate strict-linear time/vertical
  mechanism sensitivity, not the same historical TINTGR method.
- Bootstrap stage intervals are delta/4 and delta/2 with the previous
  level unchanged and nominal time zero; following stages use delta.
  The selected historical prior filter is one-sided: weight
  `0.05/(1−0.05)=1/19` for the previous level and 18/19 for the
  incoming current level. It filters the retained physical surface
  pressure anomaly in Pa separately, before log-pressure reanalysis.
  It is not the centered Robert–Asselin method and does not average
  projected log-pressure coefficients instead of physical history.
- The optional post-step vertical factors are the already tested
  [historical boundary closure](legacy-vertical-poststep.md), applied
  at each **actual single** stage interval (delta/4, delta/2, delta).
  A timescale of `None` disables that field. Velocity degrees zero
  and one, and log-pressure, are protected; this historical closure
  preserves constants but is not asserted to conserve sigma-layer mass.
- Daily means use nominal pre-step samples, excluding the zero-weight
  t=0 sample and terminal TEND state. For delta=1200 s, day one has
  71 samples, later full days 72. Wind and temperature are synthesized
  from the mean packed coefficients; physical pressure is evaluated
  at every sampled state and averaged in Pa, never decoded from a
  mean log-pressure coefficient. The returned nominal midpoint timestamp
  is the historical noon label, not the exact temporal centroid.

Each yielded day includes an immutable current/previous time-level
history and separate physical pressure state. Daily accumulation can
resume at a complete day boundary; to continue an arbitrary stage
use the stepper's `advance` on a restored two-level checkpoint.
Exact bitwise continuation requires the same software revision and deterministic
numerical runtime; transforms and Python floating-point reductions may round
differently across revisions, native builds or OpenMP teams. A checkpoint identifies
the experiment content, physical configuration,
projection, force, time/damping options, native version label, and the active
native AVX2+FMA analysis-panel / packed-analysis dispatch flags. Because
AVX2+FMA analysis panels are active by default on AVX2+FMA hardware when
`OPENLBM_SIMD` is unset or `auto`, checkpoints created under the pre-promotion
non-panel default carry a different `configuration_sha256` and are rejected by
default rather than silently resumed across dispatch modes; start a fresh
process with `OPENLBM_SIMD=avx2-fma-legacy` to resume pre-promotion non-panel
checkpoints or reproduce earlier default trajectories.
It is not a cryptographic proof of identical compiled executables or
floating-point runtime. Keep exact native/source hashes separately
for scientific or bitwise replay. Use only histories created by
`start`, `advance` or `restore`; modifying stored arrays or
reconfiguring the native model concurrently is unsupported.

## Verification and scientific boundary

The public tests use independent generated dry analytic and small native
synthetic fields, including AS geometry, exact post-step factor durations,
state/forcing ownership, one-sided pressure history, same-configuration
checkpoint continuation, strict default config readback, and actual
native historical momentum selection. The experimental class was also
checked against a separately implemented new-model dry reference
trajectory; this is an implementation-consistency check, not a
comparison with an authenticated real old dry simulation.

For physical scientific comparison, use the
[dry-only reference acceptance contract](../examples/legacy_comparison/dry-reference-contract.md),
with actual independently verified reference data and matching fields,
units, projection and history. A successful finite integration or
agreement between two implementations does not alone establish a
physical steady response or small-perturbation validity. Check genuine
residuals and field amplitudes, and report growing/transient responses
honestly. No claim of optimized historical native integration speed,
release readiness, or numerical old-model equivalence is made by this
reference-style initial Python composition.
