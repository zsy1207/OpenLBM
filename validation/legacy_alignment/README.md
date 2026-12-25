# Independent Gaussian harmonic diagnostics for dry-model comparison

This small NumPy-only diagnostic does **not** execute a model, certify an old
LBM installation, or read/convert old source files. Give it two independently
verified strictly dry daily anomaly archives on the **same** native Gaussian
grid, level interfaces and sampling clock. Keep actual authorized historical
inputs/output outside the public repository. Do not use a reference whose dry
background/initial/forcing provenance has not been independently established.
See [dry reference preparation and acceptance](../../examples/legacy_comparison/README.md)
for the separate physical-run provenance workflow.

Run from the repository root:

```sh
python -m validation.legacy_alignment.compare_daily_spectra \
    --reference /path/to/reference_daily.npz \
    --estimate /path/to/estimate_daily.npz \
    --truncation 21 --output /path/to/new_diagnostics
```

The output directory must be new. Input hashes and a combined uncompressed
512 MiB default size gate are checked. Plain numeric NPY v1/v2 member
headers and exact declared payload lengths are verified before loading.
Independent diagnostic bounds are T≤256, Y≤1024, X≤2048. There is no interpolation, replacement of
missing values, guessed units, or field transposition. The command emits a
summary JSON and per-day/level/degree power NPZ (including actual coordinates
and sampling information) with input/output fingerprints. Both input arrays
must contain named keys:

- `sigma` (K), `sigma_half` (K+1): full and exact bounding interfaces in the
  same order, spanning the unit sigma column; either orientation supported.
- `lat_north_to_south` (Y), `lon` (X), `gaussian_weights` (Y):
  degrees north/east, strict Gaussian node/weight verification; no duplicate
  cyclic endpoint. Latitude may be in reverse order if both arrays agree,
  but the field index must follow the array exactly.
- `day_sample_count`, `day_duration_seconds`, `time_midpoint_seconds`
  (D): actual positive day sample counts, effective durations and nominal
  monotonically increasing sampling times. Equal coordinates are required;
  old and new sample means must already have the same averaging semantics.
- `u`, `v`, `T` (D,K,Y,X) in m/s, m/s and K; `ps_Pa` (D,Y,X) in
  physical Pa perturbations, not logarithmic pressure and not background
  fields. Guessed or unverified historical file units are not accepted as
  physically meaningful comparisons merely because the arrays fit.

## Independent normalization and basis

Latitude quadrature weights are normalized to sum one. Longitude uses a
full-grid FFT normalized by X, removing the phase of the first grid longitude.
Scalar harmonics use associated Legendre recurrence with Condon-Shortley
phase, normalized so that the complex `Y_nm = Q_nm(sin(phi))*exp(i*m*lambda)`
has globe-mean squared magnitude one. For real inputs, degree power is
`|c[n,0]|² + 2 sum(m=1..n)|c[n,m]|²`. The implementation independently
forms the error coefficients from the difference between estimated and
reference coefficients, with correct complex phase. It does not import
OpenLBM's transform or derive its normalization from a model result.

The tangential vector projection uses normalized horizontal gradient and
radially perpendicular gradient of the scalar basis on the **unit sphere**,
dividing by sqrt(n(n+1)) for n>0. Their complex coefficients describe the
**divergent and rotational velocity** components (m/s); powers are m²/s²,
not dimensional divergence/vorticity (s⁻¹), kinetic energy (half the velocity
squared), or actual physical radii. Degree zero carries no vector harmonic.
Both components are checked together against an independent Gaussian-grid
east/north velocity-squared norm. Scalar temperature power in K² and
physical pressure power in Pa² are checked separately. A deficit from the
retained truncation is reported (not filled or dismissed as floating-point
noise); physical pressure after exp conversion need not lie in the retained
spectral band.

For grouped daily/level/degree power, relative L2 is
`sqrt(sum(weight * error_power) / sum(weight * reference_power))`.
Weights are absolute sigma thickness and actual daily duration. Degree-band
power/error share and absolute RMS are included; summaries never average
per-degree ratios. A structural zero reference gives a null ratio; a very
small nonzero modal amplitude can have a large relative error even when its
absolute error is small. Inspect absolute power/error and grid closure too.
The diagnostic is not a sole accuracy or scientific release gate: also
check individual field norms, regional structure, daily history and a
verified true physical residual where a steady solution is intended.

Analytic tests independently check scalar phase/normalization, poloidal
and toroidal velocity modes, both latitude orders, exact paired scaling,
Parseval coverage, archive clock/mismatch/size checks, and zero-reference
semantics. The tests use synthetic fields only.
