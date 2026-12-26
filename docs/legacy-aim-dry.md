# Experimental dry historical AIM diagnostic

The explicit Python module openlbm.legacy_aim.LegacyAIMDry is a research
diagnostic of a particular historical finite-step dry CLASSIC formulation.
It is not a replacement for DryLBM.apply_operator, a steady solver, or the
historical TINTGR trajectory. Prior real legacy data and code are not included;
no old-model runtime parity is claimed.

Construct a dry AS, historical_shifted model with zero pi damping and
known quadratic grid. Use the model's actual physical configuration and
basic-state revision. Basic-state pressure must be at least 1 Pa. Mutating the
basic state invalidates the diagnostic; concurrent mutation is unsupported.
Explicitly choose classic_omit_cross_ke and subtract_arithmetic_temperature_mean
when constructing the diagnostic. These are distinct historical compatibility
hypotheses. Preserve strict modern physics in the ordinary model.

- project(x) explicitly removes n=0 from every spectral row.
- apply_operator(x) samples the one-stage tendency at equal current/prior,
  projects output, and never returns the continuous physical operator.
- sample_zonal_matrix_tendency(x, nstp=1) is the raw signed tendency before
  old matrix normalization, sign changes or artificial convergence damping;
  nstp=2 is a distinct matrix-generating experiment, not the same fixed point.
  A strictly zonal basic state is required.
- modify_forcing(f) implements the separate finite-step forcing modification,
  not an ordinary tendency or embedded transient stage. Real old pressure
  forcing is currently unverified; the default rejects it.
- grid_response(x) uses physical pressure anomaly Ps_b expm1(pi); ordinary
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
    delta=2400,
    classic_omit_cross_ke=True,
    subtract_arithmetic_temperature_mean=True,
    vor_tau_days=1000,
    div_tau_days=1000,
    temperature_tau_days=1000,
)
x = aim.project(x_spec)
f = aim.project(f_spec)
projected_discrete_residual_spec = aim.apply_operator(x) + aim.modify_forcing(f)
physical_residual_spec = model.apply_operator(x) + f
```

The retained historical target for matched one-stage zonal reference and
iteration is P D_delta P x + P MODFRC(f) = 0. An old matrix generator's two
stages must not be substituted for the one-stage zonal reference when deriving
that equation. The classical update diagnostic is not proof of either the
projected finite-step or modern continuous physical residual. For comparison,
report both equation residuals separately. This interface does not build a
dense full-state operator or implement inversion; small synthetic test
matrices are solely mathematical checks. Actual verified dry old model
outputs and source/build/configuration evidence are still required.
