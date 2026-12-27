# Experimental same-zonal-base dry AIM steady diagnostic

This optional solver computes the projected **NEW** finite-step NSTP1
same-zonal-base AIM diagnostic equation. It is not the default continuous
OpenLBM steady solver, an implementation of the archived old iteration,
a guarantee of historical RFACT behavior, or verified old model parity.
Historical scalar transforms, phase settings and actual old responses
must still be independently verified. Existing dry OpenLBM defaults and
dependencies are unchanged.

## Installation and supported scope

Install the optional SciPy LAPACK dependency with `pip install 'openlbm[aim]'`
when using a release that includes this module. In an existing conda
environment with such an OpenLBM installation, install `scipy>=1.10` as
well; it is not required for the ordinary OpenLBM APIs. A nonzero AIM solve
requires this dependency. The exact-zero analytic check does not.

Only the explicitly configured NSTP1, dry CLASSIC-style finite-step
hypothesis is represented. Construct full and zonal `DryLBM` models with
the same actual spectral grid, AS vertical scheme, historical_shifted
momentum diffusion, physical settings, zero pi damping and matched
vertical/post-stage coefficients. Create `LegacyAIMDry` diagnostics with
identical explicit choices and a common fast reference profile. The
solver verifies these against the models' actual configurations, rather
than treating two independently fitted profiles as identical.

The reference basic state must be the scalar m=0 mapping of the actual
full model's present raw basic state. Use
`scalar_zonal_basic_state(full_model)` to produce this *new OpenLBM*
mapping: analyze each wind component, temperature, and absolute pressure
(in Pa) as a scalar, remove higher zonal orders, synthesize, and make
roundoff-only longitude variation exactly constant. Do not average
longitude grid values or project the winds as vectors instead. Do not
take log-pressure before this mapping. The helper verifies finite raw
temperature and pressure, and the solver verifies actual zonal
basic-state readback equals the resulting map, not an attestation about
the old executable.

The constructor rejects mismatched maps, nonzonal reference models and
NSTP2. It does not accept existing historical matrices, different matrix
and corrector basic states, unknown historical flags or imposed
precomputed inverse files. The model revision is pinned; modifying or
closing either model invalidates the solver. Concurrent use of one
solver instance or external concurrent mutation is unsupported.

## Example

Construct a single `DryLBM` model with `VerticalScheme.ARAKAWA_SUAREZ`,
`hdiff_momentum_mode="historical_shifted"`, `pi_damping=0.0`, and a quadratic
grid, and set its basic state first. Then use `LegacyAIMSteadyDry.from_model`
in a `with` block; it clones the matching zonal `DryLBM`, applies
`scalar_zonal_basic_state(full_model)` with `spectral_truncate=False` and
`warn_subtruncation=False`, wraps both models in `LegacyAIMDry` with a shared
`fast_reference_temperature`, and closes only its internal zonal `DryLBM`
handle on exit (leaving `full_model` open and unmodified). The input forcing is
in the standard packed spectral tendency layout and has no pressure source.

```python
from openlbm.legacy_aim_steady import LegacyAIMSteadyDry

with LegacyAIMSteadyDry.from_model(
    full_model,
    dt=2400,
    classic_omit_cross_ke=True,
    subtract_arithmetic_temperature_mean=True,
    vor_tau_days=1000,
    div_tau_days=1000,
    temperature_tau_days=1000,
    nstp=1,
    degree_band=2,
    max_block_bytes=384 * 1024**2,
    max_workspace_bytes=320 * 1024**2,
) as solver:
    # Explicit projection: this removes n=0 in *every* row. Inspect or retain
    # original forcing first if global-mean forcing is scientifically relevant.
    f = solver.project(f_spec)
    result = solver.solve(f_spec=f, tol=1e-10, restart=128, max_iter=512)
    if not result.converged:
        raise RuntimeError(result.termination)
    print(result.relative_projected_discrete_residual)
    print(result.relative_unprojected_modern_residual)
    response = solver.grid_response(x_spec=result.state_spec)  # canonical {'u', 'v', 'T', 'ps'} (Pa)
```

*(Post-`0.2.0`, `main`)*: `dt`, `x_spec`, and `f_spec` are the canonical parameter
names (`delta`, `state_spec`, and `forcing_spec` remain accepted as
backward-compatible aliases emitting `DeprecationWarning`), and
`grid_response(...)` returns canonical key `'ps'` (`'ps_Pa'` is deprecated).

### Manual two-model setup (advanced)

Advanced callers who want direct references to both `LegacyAIMDry` instances or
explicit ownership of both `DryLBM` models can still construct them manually
(with identical physical configuration, damping profiles, and grid):

```python
from openlbm.legacy_aim import LegacyAIMDry
from openlbm.legacy_aim_steady import LegacyAIMSteadyDry, scalar_zonal_basic_state

# Set full_model's basic state first. Use the exact scalar map in zone_model.
zone_model.set_basic_state(
    **scalar_zonal_basic_state(full_model),
    spectral_truncate=False,
    warn_subtruncation=False,
)
options = dict(
    dt=2400,
    classic_omit_cross_ke=True,
    subtract_arithmetic_temperature_mean=True,
    vor_tau_days=1000,
    div_tau_days=1000,
    temperature_tau_days=1000,
)
full = LegacyAIMDry(full_model, **options)
zone = LegacyAIMDry(
    zone_model, fast_reference_temperature=full.reference_temperature, **options
)
solver = LegacyAIMSteadyDry(
    full, zone, nstp=1, degree_band=2,
    max_block_bytes=384 * 1024**2,
    max_workspace_bytes=320 * 1024**2,
)
# Explicit projection: this removes n=0 in *every* row. Inspect or retain
# original forcing first if global-mean forcing is scientifically relevant.
f = full.project(f_spec)
result = solver.solve(f_spec=f, tol=1e-10, restart=128, max_iter=512)
if not result.converged:
    raise RuntimeError(result.termination)
print(result.relative_projected_discrete_residual)
print(result.relative_unprojected_modern_residual)
response = full.grid_response(x_spec=result.state_spec)  # canonical {'u', 'v', 'T', 'ps'} (Pa)
solver.close()  # releases cached factors; leaves full_model and zone_model open
```

The solver rejects degree-zero source coefficients and pressure forcing;
it never silently discards forcing itself. The explicit projection in
the example is a scientific choice made by the caller. Supplied projected
forcing, internally modified forcing, returned spectral state, and three
residual arrays are detached and read-only. Inspect both the unmodified
source and the modified source if comparing with other models. Experimental
pressure forcing in the lower-level diagnostic is not enabled here.

## Equation and verification

Let D_f and D_z denote the full projected one-stage diagnostic tendencies
with full and the single supplied zonal reference basic state. Let W_z be
the direct sum of the separately recorded same-order blocks of D_z.
The solved projected equation is

    (D_f - D_z + W_z)x + MODFRC(f) = 0.

It is not simply D_f x + MODFRC(f) = 0: the repeated-seam temperature
mean can mix zonal orders when meridional pressure varies. The
all-spectrum matrix action is evaluated through the verified NSTP1
diagnostic. If different old matrix/corrector mapping or phase
coefficients were actually used, the old fixed-point equation could
differ; this solver does not validate or represent that other workflow.

For eligible NSTP1 inputs the iterative target takes one full diagnostic
stage rather than three. With an exactly zonal reference, the difference
between its full and block-diagonal stages comes from higher-order
temperature modes entering the repeated-seam mean and acting on the
zonal basic-state pressure gradient. The solver propagates only this
difference through the same implicit degree solves and vertical diffusion,
then subtracts it from the full stage. With mean subtraction disabled the
difference is zero. This factorization preserves the equation in exact
arithmetic, not each FP64 summation. It falls back to the original three
actions for derived models/diagnostics, any nonzero higher-order basic
log-pressure Laplacian, or an oversized seam-grid temporary. Requests
within 128 FP64 machine epsilons of zero also use the literal sequence;
the requested tolerance is never raised. For both paths, final convergence
is gated by the independent explicit sum of every zonal order.

Only the numerical preconditioner is approximate: degree-banded
single-precision real (m=0) / complex (m>0) LAPACK factors constructed
from the strictly zonal same-order action, with the requested maximum
degree-band width (clamped to truncation). The optional nonnegative
preconditioner shift is a numerical choice, not old RFACT. It does not
modify the outer equation. Flexible FP64 restarted GMRES computes the
candidate; a separate final sum of independent single-order sampled
actions gates convergence. Iteration limit or failed final tolerance
returns a finite `converged=False` result; numerical failure raises.
A new exact-zero supplied source has analytic-zero verification and does
not build or use factors; it is not labeled as a streamed verification.

All reported equation norms use fixed per-field scaling: divide vor/div
by 1e-6, temperature by 1 K, log-pressure by 1e-3 before taking L2.
This is a declared solver scaling, **not** the ordinary DryLBM energy
norm or archived update-difference diagnostic.

- `projected_discrete_residual_spec`: independent streamed final
  discrete equation residual; relative norm uses MODFRC(f).
- `projected_full_stage_residual_spec`: D_f x + MODFRC(f), same
  denominator, not the general fixed-point equation.
- `unprojected_modern_residual_spec`: ordinary unprojected modern
  L(x) + supplied projected f, including any n=0 output. Its relative
  norm uses that supplied f and is not the convergence criterion.

The result stores both actual scaled forcing norms, absolute scaled
per-field norms, and relative discrete per-field residuals in order
(vor, div, T, lnPs). A zero field denominator yields a relative value
of None, with its absolute scaled residual available. In the exact zero
total source case use the absolute scaled equation norm. Candidate
matvecs, final streamed calls and cached/current factor assembly calls
are separately reported. A small discrete residual alone is not
scientific old parity or a small unprojected modern residual.

## Resource scope

Factor-build and mapping estimates are checked before solver numerical
array allocation, and the Krylov workspace estimate is checked before
case-specific allocation. The Arnoldi basis is FP64. The solver uses the smaller
of two conservative workspace estimates, retaining the original FP64 preconditioned
basis for small systems or restarts when tiling and storing order scales would cost
more. For the lower-memory representation, each preconditioned
basis column stores the original real/imaginary FP32 LAPACK outputs
and the original FP64 rescaling factor for each zonal order. This representation
reconstructs the original FP64 preconditioned entries without additional
rounding; it does not cast the already rescaled column to FP32. Arnoldi uses
the actual FP64 preconditioned vector. At an update, a bounded FP64 row tile
reconstructs the saved entries and accumulates the solution. Its matrix-vector
summation may differ at ordinary FP64 roundoff from a single dense BLAS call.
These storage arrays are reused across restarts and released before final
independent verification. There is no full global-state dense
matrix. The factors may be reused for subsequent forcings, or released
explicitly with `clear_factors()`. A process-level allocation failure
propagates; a successfully constructed factor cache remains usable.
After handling the exception, retry with a smaller restart or release
the cache before another solve. An allocation exception's traceback
can retain temporary arrays until the traceback itself is released. Metadata index and actual retained
factor bytes are reported separately, with requested/effective restart
and effective degree band. The budget uses conservative pivot-width and
temporary-array allowances.

These estimates cover the solver's Python numerical arrays, not Python
object overhead, the caller-owned models/diagnostics and their internal
transform storage, native or SciPy/BLAS/LAPACK workspaces, allocator
overhead, all Python package imports, or total process RSS. Use an actual
process memory limit if that is required. Even the same resolution and
solver controls may succeed in one fresh process with a given virtual
address-space limit and fail to allocate in another process or after
previous workloads. The estimates are not an operating-system memory
guarantee. Different problem sizes, preconditioners and restarts can
lead to convergence failure: no fixed
iteration or memory-performance guarantee is asserted.

Public tests use only synthetic data. Historic real dry runs and
independent scientific comparison remain separate work.
