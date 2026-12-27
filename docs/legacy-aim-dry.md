# Experimental dry historical AIM diagnostic

The explicit Python module openlbm.legacy_aim.LegacyAIMDry is a research
diagnostic of a particular historical finite-step dry CLASSIC formulation.
It is not a replacement for DryLBM.apply_operator, a steady solver, or the
historical TINTGR trajectory. Prior real legacy data and code are not included;
no old-model runtime parity is claimed.

Construct a dry AS, historical_shifted model with zero pi damping and
known quadratic grid. Use the model's actual physical configuration and
basic-state revision. Basic-state pressure must be at least 1 Pa and the actual
basic-state temperature must be finite and positive. Mutating the
basic state invalidates the diagnostic; concurrent mutation is unsupported.
Explicitly choose classic_omit_cross_ke and subtract_arithmetic_temperature_mean
when constructing the diagnostic. These are distinct historical compatibility
hypotheses. Preserve strict modern physics in the ordinary model.

A historical full/zonal pair uses a common fast gravity split derived
from the original full basic-state thermal reference, including the old
duplicated longitude in that arithmetic average. If two separately created
models compute their own means, the resulting split need not be identical.
For a controlled pair, pass the detached full diagnostic's
reference_temperature to the zonal diagnostic as the explicit
fast_reference_temperature argument, and check shares_fast_split(other).
The latter checks the exact geometry, stage and gravity/damping
coefficients; it does not verify matching rotation or optional vertical
mixing. Keep those matched for the full-minus-zonal difference. When the
fast coefficients are common, the common rotation contribution cancels
from the difference, but not from the matrix's sampled zonal action.

A supplied zonal base must also be independently validated. The old
zonal mapping analyzed each basic field as a scalar, retained m=0 and
synthesized it (including *absolute* surface pressure before its logarithm).
Simply taking a longitude mean or projecting winds as a vector is not a
verified substitute for that operation. This diagnostic neither generates
nor certifies the exact old zonal basic state.

- project(x) explicitly removes n=0 from every spectral row and rejects
  nonzero retained input coefficients that would become zero on conversion
  to float64.
- apply_operator(x) samples the one-stage tendency at equal current/prior,
  projects output, and never returns the continuous physical operator.
- sample_zonal_full_tendency(x, nstp=1) retains the full projected zonal
  action, including any cross-order coupling.
- sample_zonal_matrix_tendency(x, zonal_order=m, nstp=1) samples only the
  recorded order block. It requires single-order input and returns zeros
  in all other order coefficients, before normalization, sign changes or
  artificial convergence damping. A strictly zonal basic state is required.
  nstp=2 is a distinct matrix-generating experiment, with no intermediate
  projection. A seam-inclusive arithmetic temperature mean can create
  cross-order effects over a zonal base with varying surface pressure,
  so a recorded order block must not be mistaken for the full zonal action.
- apply_zonal_matrix_tendency(x, nstp=1) applies the sum of all recorded
  order blocks to a full-spectrum projected vector without storing or
  independently evaluating each block. For strictly zonal basic fields,
  ordinary NSTP=1 terms preserve order; the seam-inclusive arithmetic
  temperature perturbation mean is restricted to its m=0 input and output
  before the implicit solve. This gives the same action as summing
  independent one-order samples up to FP64 transform roundoff, in one stage
  with O(state) workspace. It does not approximate NSTP=2 (which must
  use explicit order samples), certify historical basic-state mapping or
  old executable agreement, or solve a steady equation.
- modify_forcing(f) implements the separate finite-step forcing modification,
  not an ordinary tendency or embedded transient stage. Real old pressure
  forcing is currently unverified; the default rejects it.
- grid_response(x_spec) uses physical pressure anomaly Ps_b expm1(pi) and
  returns canonical keys `{'u', 'v', 'T', 'ps'}` (the legacy key `'ps_Pa'`
  is retained as a deprecated alias emitting `DeprecationWarning`); ordinary
  modern linear pressure output is left untouched. When comparing an actual
  historical raw file, verify whether its writer emitted anomalies or absolute
  fields and the actual pressure unit. Do not subtract the basic state twice.
- update_norm(a,b) reports the old grid update diagnostic, including one
  repeated longitude, not a convergence residual.

For example, for an already configured and fixed dry model with packed
response and forcing vectors in the model's real spectral layout:

```python
from openlbm.legacy_aim import LegacyAIMDry

aim = LegacyAIMDry(
    model,
    dt=2400,
    classic_omit_cross_ke=True,
    subtract_arithmetic_temperature_mean=True,
    vor_tau_days=1000,
    div_tau_days=1000,
    temperature_tau_days=1000,
)
x = aim.project(x_spec=x_spec)
f = aim.project(x_spec=f_spec)
projected_full_stage_residual_spec = aim.apply_operator(x_spec=x) + aim.modify_forcing(f_spec=f)
physical_residual_spec = model.apply_operator(x) + f
response = aim.grid_response(x_spec=x)  # canonical keys {'u', 'v', 'T', 'ps'} (Pa)
```

*(Post-`0.2.0`, `main`)*: `dt`, `x_spec`, and `f_spec` are the canonical parameter
names (`delta`, `state_spec`, and `forcing_spec` remain accepted as backward-compatible
aliases emitting `DeprecationWarning`), and `grid_response(...)` uses `'ps'` as the
canonical surface-pressure anomaly key (`'ps_Pa'` is deprecated).

For the old fixed-point iteration, let D_f and D_z be full projected
one-stage tendencies evaluated with full and zonal basic fields respectively.
Let Z_blk be the direct sum of the recorded same-order blocks of D_z.
In the matched same-zonal, same-R case the finite-step correction matrix
is -Z_blk+R, with R an artificial convergence term. At a fixed point the
two matching R contributions cancel, giving
(D_f-D_z+Z_blk)x + P MODFRC(f) = 0. If the actual matrix and corrector
zonal references or R diagonals differ, the equation must instead retain
their distinct actions and the difference R_corrector - R_matrix.
An existing inverse with unknown provenance does not establish this
matched case. Only when D_z equals its block
restriction does this reduce to D_f x + P MODFRC(f) = 0. The code example
above is a full-stage residual, not a general old fixed-point residual.
A two-stage matrix generator replaces Z_blk with the blocks of the
two-stage sampled action while the iteration difference is still one-stage;
this is not an interchangeable equation. The classical update diagnostic is not proof of either the
projected finite-step or modern continuous physical residual. For comparison,
report both equation residuals separately. This interface does not build a
dense full-state operator or implement inversion; small synthetic test
matrices are solely mathematical checks. Actual verified dry old model
outputs and source/build/configuration evidence are still required.

For the optional explicitly experimental NEW same-zonal NSTP1 steady
equation, see [experimental AIM steady diagnostic](experimental-aim-steady-dry.md).
It is a separate SciPy-dependent solver, not a change to this diagnostic or
to the default modern steady solver, and it does not verify old executable
parity.
