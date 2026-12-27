# June 2022 ERA5 dry T42L20: a reproducible historical-integration case

**Scope.** Fixed single-month ERA5 basic state, fixed prescribed Pakistan–northwest
India (PNWI) thermal perturbation, zero humidity and other forcing, 30-day dry
integration. The heating is an independent numerical reconstruction from Fu et
al. (2024)'s public figure, **not the authors' raw forcing**. June 2022 is one
real monthly mean, **not the June climatological basic state used by Fu et al. (exact averaging years not confirmed)**; this is not
a forecast, exact paper reproduction, or attribution study. We also used a
different archived NCEP summer climatology for a controlled background
sensitivity. There is no implication that the NCEP case is June.

This workflow recreates the physical input and runs OpenLBM without historical
LBM sources, binaries, grids or data archives. The old-model comparison is a
separate verification activity requiring independently authorized old-model
access, exact same decoded input and its own acceptance record. No old software,
raw ERA5, original EPS, private archive, or raw response is distributed here.

## 1. Obtain the sources

Use a checkout containing this recipe, `examples/reconstruct_fu_forcing.py`,
and the historical dry API. Install the native wheel built from the checkout,
or build that checkout locally per [building-from-source.md](building-from-source.md).
Do not assume an older published wheel has the current historical APIs. SciPy
is needed for NetCDF3 source-identity checks and independent figure digitization,
not for the OpenLBM core. Run this example in a Python environment with NumPy,
SciPy and that exact OpenLBM installation. For exact input-byte reproduction,
the validated preparation environment is Linux x86-64, Python 3.12,
NumPy 2.3.5 and SciPy 1.17.0. These pins are **only for this independent
recipe**, not restrictions on OpenLBM's default dependencies. From the
checkout root, for example:

```bash
python3.12 -m venv .venv-june-exact
. .venv-june-exact/bin/activate
python -m pip install "numpy==2.3.5" "scipy==1.17.0" .
# Alternatively replace the final "." with the path to the verified wheel
# built from the matching checkout; no other version should be substituted.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Keep the strict physical-input identity check even with these versions; last
bits can differ across numerical builds. A separate newer-build test
(NumPy 2.5.5, SciPy 1.18.1) was correctly refused by the strict check.
Do not bypass it to claim a historical match; a distinct sensitivity may use
`--allow-new-input` with its own manifest and results.

Retrieve the [NCAR GDEX d633001 ERA5 monthly means](https://gdex.ucar.edu/datasets/d633001/)
using NCSS's co-located global 2° sample (original 0.25° grid, stride 8, **not
area-conservative averaging**). Two files, approximately 7.3 MB and 0.27 MB:

```bash
curl --fail --location --retry 2 --max-time 300 \
  'https://tds.gdex.ucar.edu/thredds/ncss/grid/aggregations/d633001/1/TP?var=U_component_of_wind_isobaric_Average&var=V_component_of_wind_isobaric_Average&var=Temperature_isobaric_Average&north=90&south=-90&west=0&east=359.75&horizStride=8&time=2022-06-15T00%3A00%3A00Z&accept=netcdf' \
  -o uvt-202206-native2deg.nc
curl --fail --location --retry 2 --max-time 300 \
  'https://tds.gdex.ucar.edu/thredds/ncss/grid/aggregations/d633001/2/TP?var=Surface_pressure_surface_Average&var=2_metre_temperature_surface_Average&var=10_metre_U_wind_component_surface_Average&var=10_metre_V_wind_component_surface_Average&north=90&south=-90&west=0&east=359.75&horizStride=8&time=2022-06-15T00%3A00%3A00Z&accept=netcdf' \
  -o sfc-202206-native2deg.nc
```

Check both observed time bounds, **2022-06-01 00:00Z to 2022-07-01 00:00Z**;
the nominal midpoint is June 16, not a time interpolation. Both datasets use
91 latitudes (90°N to 90°S), 180 longitudes (0° to 358°E), pressure-level
u/v [m/s], T [K], true **surface** pressure Ps [Pa, not mean sea-level
pressure], T2m [K], and U/V10m [m/s]. All 37 isobaric levels are present,
1 through 1000 hPa; convert to Pa. The actual data have complete finite
values. The script compares all dimensions, units, metadata and array hashes;
only the dynamic NCSS `Translation Date` is normalized (raw checksum recorded
separately). An updated or different dataset is not this exact test.

| Source | Observed bytes | Raw SHA-256 |
|---|---:|---|
| Pressure levels | 7,278,272 | `3f2c22bb664a5d3de73880e6a3ee970ad1f97b8149bdff6933be5659ee13f5f8` |
| Surface | 268,008 | `aec5deeaa57ecf8a2e235533f6dc14f50120c532f628469efa30bee7b6c32fe2` |

Next obtain the [CC BY 4.0 public Zenodo archive](https://doi.org/10.5281/zenodo.10822010)
for [Fu et al. (2024), Science Advances](https://doi.org/10.1126/sciadv.adk9250)
and extract only the validated member `Pakistan/figs/figs7.eps` (552,237 bytes;
SHA-256 `50a7404c462fa4722251fdec8434ff65632f67c5c4174814831ebb0c3176d0fb`).
The existing public example reads the EPS as text; do not execute source code
or PostScript from the archive.

```bash
python examples/reconstruct_fu_forcing.py --eps figs7.eps --output heat-candidates
python examples/june2022_dry.py prepare \
  --pressure uvt-202206-native2deg.nc --surface sfc-202206-native2deg.nc \
  --candidates heat-candidates/forcing_candidates.npz --output june2022-input
```

The forces are taken from
`pnwi_visible_nodes_plus_bounded_tail_heating_K_per_s`: the digitizer solves 21
identified horizontal node values of the visible figure slice and retains
them; the other 8,171 nodes use a fitted Gaussian sensitivity with assumed
tail below 1 K/day at the peak slice. The visible 20-level profile scales this
horizontal pattern; separability and unknown-tail behavior are assumptions.
No heating values, tail or parameters are fitted to old/new response fields.
Candidate coordinates align with T42 latitudes/longitudes, reverse only
latitude; the plotted sigma values have rounding up to about 4.33e-6, so
preserve nominal native level index (no reconstructed vertical extrapolation).
Peak after encoding: 7.486841 K/day at σ=0.45446919, 29.30136°N,
73.125°E. Neither the full author forcing nor its spectral projection is
recoverable solely from the plotted figure.

## 2. Prepare raw sigma-level basic state

The script constructs the fixed T42L20 (64×128×20) grid with surface-first
sigma and adjacent half interfaces; exact grid and six SI constants are in code.
For each *source* column, target pressure is

```math
p_k = \sigma_k\,\overline{P_s},\qquad
a = \frac{\log(p_k/p_l)}{\log(p_h/p_l)},\qquad
X_k=(1-a)X_l+aX_h.
```

Only bracketing above-ground pressure levels may enter the interpolation,
where \(p_l < p_h\). If the higher-pressure bracket is unavailable or below
ground, use the colocated 2m temperature or 10m wind as a lower-atmosphere
anchor, with approximate pressure
\(p_h=\overline{P_s}\exp[-gz/(R_d\overline{T_{2m}})]\).
Reject missing brackets, above-top extrapolation and subterranean values.
This is log-pressure interpolation of *monthly means*; it is not remapping
each instantaneous ERA5 column, nor an exact calculation of pressure at a
geopotential height. On this input, approximate cos(latitude) area shares
using these surface anchors in the lowest three levels are 93.94%, 17.18%,
0.962% for winds and 92.52%, 15.77%, 0.906% for T; none above level 3.
The lowest model levels are therefore particularly sensitive to this choice.

After vertical interpolation, interpolate each sigma layer (and Ps) onto
the Gaussian grid via linear latitude and periodic bilinear longitude.
Wind components are interpolated geographically, not as a rotated Cartesian
vector; coarse 2° sampling and bilinear interpolation are neither mass
conservative nor high-resolution reconstructions. No independent orography
field is introduced; terrain influence enters through true monthly Ps.

For the historical comparison the native U,V,T and heating are rounded to
IEEE binary32 then decoded into float64. Ps is similarly rounded **in hPa**,
then decoded back to Pa, matching historical storage; do not round in Pa.
All physical hashes in the preparation receipt are SHA-256 over contiguous
little-endian float64 decoded bytes, with north-first latitude. The exact
historical common input has been reproduced from these public sources on
the validation environment. A one-ULP change in derived data counts as
different input. Other SciPy/NumPy implementations may differ in final bits;
`--allow-new-input` permits an explicitly different local sensitivity, never
inherits the historical comparison record. Keep `prepared.json`, `input.npz`,
source version and actual artifact identity private or according to source terms.

## 3. Run the model (explicit historical compatibility)

```bash
# unset OPENLBM_SIMD before comparing reference default behavior
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/june2022_dry.py run \
  --prepared june2022-input --days 1 --output june2022-smoke
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/june2022_dry.py run \
  --prepared june2022-input --days 30 --output june2022-run
```

To include all eight dry daily fields, append `--diagnostics` to the
`run` command. The default four-field archive remains unchanged. The
additional per-day NPZ members `w_Pa_s`, `z_m`, `psi_m2_s`, and
`chi_m2_s` are native full-level historical dry diagnostic perturbations;
W is pressure velocity (not geometrical m/s), Z uses configured gravity,
and psi/chi average the current and retained previous wind fields at each
accepted sample. The run receipt records their doubled contribution count
and normalization weight. For the exact definitions, sampling and standard
I/O conventions, see [full dry historical daily outputs](legacy-tintgr-dry.md#full-dry-historical-daily-outputs-opt-in).
The old restart contains both physical core slots but no terminal W/Z/psi/chi
observations; the terminal archives remain unchanged.

Use a fresh output directory for each run. The standard OpenLBM model remains
strict linear dry; this comparison **explicitly** requests historical
Arakawa–Suarez spatial discretization, historical shifted momentum diffusion,
historical time integration with historical dry quadratic KE enabled, and raw
(nonprojected) basic state. The heating is transformed into the native
temperature spectral block; all other forcing blocks remain zero. Filtering the
basic state would change the experiment. A warning about background
sub-truncation power is expected for a raw coarse-source ERA5 state and is not
a signal to project it silently.

| Configuration | Value |
|---|---|
| Nominal time | 30 days, dt = 1200 s, 2160 nominal steps; two extra startup stages |
| Newtonian damping e-fold days | surface-to-top 0.5,0.5,0.5,5, fourteen 30s, 1,0.5 |
| Rayleigh momentum rate | thermal rate + \((1+\tanh((-8000\ln\sigma+8000\ln\sigma_{top})/7000))/(30\,86400)\) |
| Horizontal diffusion | order 2 (fourth-order Laplacian), historical shifted momentum, 7197.12 s e-fold |
| Implicit vertical diffusion | 1000 days for vorticity, divergence and temperature |
| Direct log-pressure damping | zero |
| Initialization | zero perturbation; fixed forcing/background; synthetic model clock, not observed calendar dynamics |

Output per-day NPZ arrays are north-to-south U/V [m/s], T [K] and **pressure
anomaly** [Pa], not totals. Day one has 71 accepted left-endpoint samples
(85,200 averaging seconds); later days have 72 (86,400 s). Their nominal
midpoints are day index + 0.5 days. The two-level checkpoint retains native south-first pressure history;
separate `terminal-physical.npz` gives north-first physical GA and GB for
comparison. Both retained terminal time levels and physical pressure history are separate; GB is the retained filtered previous
level, not an unfiltered tendency or a day average. Finite 30-day integration
does not establish a steady solution. Save actual native artifact digest,
requested and effective configuration, all input/grid and output identities,
and exactly which time-history field was compared.

## 4. How to assess the same-input old/new experiment

For an independently authorized old-model run, compare identical decoded
basic and thermal arrays, grid orientation, physical settings, timing and both
terminal fields. Verify whole experiment inputs and clock *before* comparing
responses; evaluate per-variable/per-day/per-level errors in physical units,
area and sigma thickness weighting globally and regional strata (East Asia and
the heating source region). Report weighted RMSE, max absolute error, relative
L2 for strong signals and spatial anomaly correlation where defined, together
with weak-signal absolute bounds and separately tracked old storage rounding.
Never treat undefined correlation as 1, or a daily mean as a terminal state.
Engineering tolerances must be frozen before looking at response differences.
An OpenLBM-only reproduction smoke test is not evidence of old/new agreement.
Use the independently accepted comparison record for numerical claims.

**Independently accepted development snapshot only** (source
`53b7d23f1d6932d6d79f8f88606ca2d578c7ec07`, CI run
[52111136533](https://github.com/zsy1207/OpenLBM/actions/runs/52111136533)):
30 daily means plus both terminal slots for the June case passed 4,422/4,422
independent strata per artifact. Across U,V,T,Ps, all-days weighted global
relative L² ranged 2.518e−8–2.556e−8; the minimum of their all-days weighted
anomaly correlations was 0.9999999999999996. All-days weighted global RMSE
in U,V,T,Ps respectively: 4.0639e−9 m/s, 3.2226e−9 m/s,
1.7724e−9 K, 2.4572e−7 Pa. Largest terminal global relative L² 9.752e−11.
These are not bitwise old/new matches. Repeat on actual final release
artifacts and retain the separate independent acceptance record. No claim of
general old-model equivalence or exact Fu reproduction follows.

## Attribution

Contains modified Copernicus Climate Change Service information 2026.
Neither ECMWF nor the European Commission is responsible for this use.
ERA5: [Hersbach et al. (2020)](https://doi.org/10.1002/qj.3803),
[Copernicus licence](https://cds.climate.copernicus.eu/licences/licence-to-use-copernicus-products),
distributed via [NSF NCAR GDEX d633001](https://gdex.ucar.edu/datasets/d633001/).
Follow applicable terms for retrieved data.

Fu, Zheng-Hang; Zhou, Wen; Xie, Shang-Ping; Zhang, Ruhua; Wang, Xudong
(2024), *Dynamic pathway linking Pakistan flooding to East Asian heatwaves*,
[article](https://doi.org/10.1126/sciadv.adk9250),
[code/figure archive](https://doi.org/10.5281/zenodo.10822010),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Independent numerical adaptation of visible vector heating constraints, with
unknown-tail assumptions; no author raw fields or original figure included.
