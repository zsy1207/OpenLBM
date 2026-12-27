# Experimental historical sigma vertical post-step

OpenLBM's default modern, dry equations and integration schemes are unchanged.
This experimental opt-in step isolates one historical vertical diffusion
discretization for compatibility studies. It is **not** a replacement
conservative finite-volume mixing scheme or an exact implementation of the
legacy LBM integrator. It does not add moisture, reproduce historical
leapfrog startup/time filtering, or change any steady-state operator.

## Mathematical contract

Use the supplied full sigma values and interfaces (either consistent storage
orientation, spanning 0 through 1). In surface-to-top order let
`d_k = h_k - h_{k+1}`, where `h` denotes interfaces. The center distance
at an interior interface is the separation of the adjacent full levels. At the
surface or top it is the distance between the respective full level and
boundary interface.

Given a positive layer timescale `tau_k` **in days**, set
`r_k = 1/(86400 tau_k)` in s⁻¹. With left and right center distances
`ell_k` and `q_k`, the interior row acts independently on each spectral
mode as

```text
(V x)_k = (r_k/d_k) [(x_(k-1) - x_k)/ell_k + (x_(k+1) - x_k)/q_k].
```

At either boundary, the sum of the two inverse distances multiplies the
difference to the one available neighbor. This historical boundary
closure preserves constants, but generally **does not conserve the
sigma-thickness weighted column integral**. A single layer has no neighbor;
the opt-in implementation uses identity there. Do not use this closure
where conservative mixing is required.

The backward-Euler post-step solves

```text
(I - delta V) x_after = x_before.
```

Here `delta` is the stage's clock increment in seconds (not twice the
increment). A nominal 1,000-day parameter need not be a weak damping:
center-distance and layer-thickness factors can make the eigenmode
timescales orders of magnitude shorter in thin layers. No single
effective drag constant is substituted for this matrix.

Vorticity and divergence skip all degree-zero and degree-one modes,
including the real and imaginary components of the degree/order-one
mode. Temperature includes degree zero. The surface log-pressure block
does not change. Set a field's timescale to `None` to disable that field
explicitly. Positive scalar and per-level array timescales are accepted;
invalid or nonrepresentable coordinates, rates and states fail closed.

## Usage

```python
import numpy as np

from openlbm import DryLBM
from openlbm.legacy_time import LegacyVerticalDiffusion

with DryLBM(truncation=7, nlev=5, num_threads=1) as model:
    model.set_basic_state_rest()
    heating = np.zeros((model.nlev, model.nlat, model.nlon))
    heating[2] = 1.0 / 86400.0  # K/s, synthetic example
    f = model.state_grid_to_spec(T=heating)
    mixing = LegacyVerticalDiffusion.from_model(
        model,
        dt=1200.0,
        vor_tau_days=1000.0,
        div_tau_days=1000.0,
        temperature_tau_days=1000.0,
    )
    split = mixing.step(model, f_spec=f)
    state = split.state_spec
    # Subsequent step from the previous state:
    split = mixing.step(model, x0_spec=state, f_spec=f)
```

*(Post-`0.2.0`, `main`)*: `dt` and `x_spec` (on `mixing.apply(x_spec=...)`) are the
canonical parameter names; `delta` and `state_spec` remain accepted as
backward-compatible aliases emitting `DeprecationWarning`.

The result's `modern_step_info` describes the native modern
semi-implicit step **before** the optional post-step. Its residual must not
be attributed to the returned mixed state, the historical equations, or a
steady solution. To use a standalone state produced elsewhere on the same
grid, call `mixing.apply(x_spec)` (or deprecated alias `state_spec=`). The class caches small tridiagonal
factors by field, uses a stable positive-gap elimination, and solves
contiguous mode groups in linear work with a single independent output
state. The explicit modern step retains its existing native scratch/cache
behavior. No configured basic state or caller-provided vector is modified.

Tests use synthetic levels, closed-form two-layer eigensolutions, a separate
dense linear solve, reversed coordinates, stiff but representable layers,
invalid input rejection, and a small real native step. They require no
Fortran source, old executable, or external atmospheric dataset.

```bash
python -m pytest tests/test_legacy_vertical_diffusion.py
```
