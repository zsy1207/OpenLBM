# Experimental historical two-level time mechanism

The opt-in `openlbm.legacy_history.LegacyTwoLevelTime` primitive separates
the historical **time-control** mechanism from the continuous spatial
operator. It is useful for controlled same-input comparisons. It does not
reconstruct the full legacy LBM, select historical vertical coordinates or
forcing, add moisture, turn the strict dry linear operator into nonlinear
dynamics, or change any existing OpenLBM default or native ABI.

## Explicit fast split and historical row weighting

For each real spherical harmonic, let the supplied layer vectors be ordered
consistently with the model's packed fields. Let H map temperature to
geopotential, M map divergence to minus temperature tendency, g map
dimensionless log-pressure to geopotential, and s be positive sigma layer
thicknesses summing to one. The horizontal Laplacian eigenvalue
`lambda = -n(n+1)/radius²` is nonpositive.

The chosen fast tendency at state A is

```text
fast_z = -r_v z_A
fast_D = -lambda (H T_A + g pi_A) - r_d D_A
fast_T = -M D_A - r_T T_A
fast_pi = -s^T D_A
```

The caller supplies the full continuous tendency F = L(A) + forcing at
the **current** state A. Define E = F - fast(A). The API does not silently
substitute an AS or SB physical operator. Explicit positive/zero damping
rates r_v, r_d and r_T are given per degree and level, in s⁻¹. Analytically,
fast(A) + E equals the supplied continuous tendency. The historical
discrete split is nevertheless a different time scheme.

Use a retained previous level B and stage interval delta. Define the
layer-wise weights B_D = 1 + 2 delta r_d and C_T = 1 + 2 delta r_T.
The divergence midpoint solves

```text
[ diag(B_D C_T) - delta² lambda (H M + diag(C_T) g s^T) ] D_mid
    = C_T [(1 + delta r_d) D_B + delta E_D]
      - delta lambda [ H ((1 + delta r_T) T_B + delta E_T)
                      + C_T g (pi_B + delta E_pi) ].
```

The new state is then

```text
z_next = (z_B + 2 delta E_z)/(1 + 2 delta r_v)
D_next = 2 D_mid - D_B
T_next = (T_B + 2 delta (E_T - M D_mid))/C_T
pi_next = pi_B + 2 delta (E_pi - s^T D_mid).
```

This historical elimination is **not** the ordinary coupled midpoint
matrix when level-dependent thermal damping does not commute with H.
The independent full-block test uses the equivalent transformed
hydrostatic coupling `diag(C_T)^(-1) H diag(C_T)`. It agrees with the
ordinary physical midpoint coupling only when the relevant matrices
commute (e.g. uniform thermal damping). Do not take this historical
choice as a universally preferable discretization.

The Python implementation factorizes each degree block via partial-pivoting LU
during setup, rejecting singular or nonfinite blocks. For stages whose degree
blocks are all well-conditioned and accurately inverted, it retains one
`(T + 1, K, K)` float64 inverse array and evaluates packed-mode chunks with a
single batched contraction (or direct scalar multiplication when `K = 1`),
bounding the chunk width by the `width * K^2` inverse-gather scratch allocation.
If any degree block in a stage is ill-conditioned or fails the setup inverse
residual check, that stage falls back to retaining the partial-pivoting LU
factors and permutations and executes the stable triangular row solve. The
retained-factor memory gate and `factor_bytes` account for the exact bytes of
all retained stage plans. Floating-point contraction order can differ from
earlier per-degree Python implementations at roundoff; exact bitwise replay
requires the same software revision and runtime. This remains an experimental
Python primitive, not a native integrator.

## Bootstrap, physical pressure history and sample clock

Nominal time begins at zero, with independent current and previous
states. Two initialization stages use delta = dt/4 and dt/2, with the
same retained previous level B. Neither stage advances nominal time or
filters or replaces B. Thereafter each regular stage uses delta = dt.
Before replacing the current level, the retained previous level updates
with the one-sided weight

```text
beta = 0.05/(1 - 0.05) = 1/19
B_retained = beta B + (1-beta) A.
```

For a linear transform, filtering the spectral wind and temperature
coefficients is equivalent to filtering the grid fields. For pressure
this is not true: the two distinct physical surface-pressure anomaly
fields Pbar*expm1(pi) are retained in Pa, mixed there, and only then
analysed via log1p(anomaly/Pbar). The physical filtered previous field
remains separately stored from its truncated analysed coefficients.
No extra symmetric Robert–Asselin filter is applied.

This deliberately historical recurrence is not the exact continuous
constant-forcing update: the long-time increment for the scalar
constant-forcing exercise approaches 36/37 times dt times the forcing.
That analytic check also detects substituting an incorrect filter
coefficient or a symmetric time filter.

The independent sample clock accepts fixed integral-second dt less
than a day and dividing one day. Complete both bootstrap stages before
requesting daily samples. Each sample refers to the **pre-step
current state**. Nominal t=0 has zero weight, since the elapsed
interval is zero; all positive left endpoints before the terminal
time have weight dt. The terminal state is not sampled. Consequently,
the first full day has 86400/dt - 1 positive samples; later days
have 86400/dt samples. Average physical pressure anomalies, not the
exponential of daily mean log-pressure.

## Example: synthetic fixed split

The following small demonstration uses explicitly chosen, synthetic
fast coefficients, **not** claimed historical AS coefficients. The
continuous tendency still uses the actual current OpenLBM operator.

```python
import numpy as np

from openlbm import DryLBM
from openlbm.legacy_history import LegacyTwoLevelTime

with DryLBM(truncation=3, nlev=3, num_threads=1) as model:
    model.set_basic_state_rest()
    k, t = model.nlev, model.truncation
    zero_rates = np.zeros((k, t + 1))
    stepper = LegacyTwoLevelTime.from_model(
        model,
        dt=600,
        radius=6.371e6,
        hydro=np.eye(k) * 100.0,
        temperature_divergence=np.eye(k) * 50.0,
        pressure_geopotential=np.full(k, 80000.0),
        sigma_thickness=np.abs(np.diff(model.sigma_half)),
        rayleigh_vor=zero_rates,
        rayleigh_div=zero_rates,
        newtonian_T=zero_rates,
    )

    heating = np.zeros((k, model.nlat, model.nlon))
    heating[1] = 1.0 / 86400.0  # K/s
    forcing = model.state_grid_to_spec(T=heating)

    history = stepper.start()
    for _ in range(2):
        history = stepper.advance(
            history, model.apply_operator(history.current_spec) + forcing
        )

    # One nominal day. Keep the physical pressure anomaly samples in Pa.
    weighted_pressure = np.zeros_like(history.current_pressure_anomaly_pa)
    duration = 0
    while (sample := stepper.sample_clock(history, total_days=1)) is not None:
        weighted_pressure += sample.weight_seconds * history.current_pressure_anomaly_pa
        duration += sample.weight_seconds
        history = stepper.advance(
            history, model.apply_operator(history.current_spec) + forcing
        )
    assert duration == 86400 - 600
    mean_pressure_anomaly_pa = weighted_pressure / duration
```

*(Post-`0.2.0`, `main`)*: `dt` is the canonical stage-interval parameter name
(`delta` remains accepted as a backward-compatible alias emitting `DeprecationWarning`).

Keep the model's grid, coefficients, forcing and basic state fixed throughout
a trajectory. A history belongs to the stepper that created it; caller
arrays and returned readonly histories are not mutated by advancement.
Invalid or unrepresentable pressure, input, factor and clock configurations
fail rather than returning a partial state. The optional historical
[vertical post-step](legacy-vertical-poststep.md) is separate; this time
primitive alone does not enable it or claim full historical reproduction.

Independent tests compare the historical noncommuting row system against
a full coupled dense solve for multiple modes and both layer orientations,
a closed scalar forcing recurrence, exact first-day/terminal sampling,
physical Pa versus log pressure filtering, transaction/space guards, and
actual small native Gaussian pressure transforms near high latitude.

```sh
python -m pytest tests/test_legacy_history.py
```
