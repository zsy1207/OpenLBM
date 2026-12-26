# Independent dry-sigma tangent-linear verification

This opt-in scientific verification tests the **discrete physical linear
operator**, rather than steady-solver convergence, agreement with another
implementation of that linear operator, or reproduction of an observed event.
The [equation document](../../docs/equations.md) fixes the physical equations,
units, discrete operators, sigma ordering, and source conventions. The
[commit-locked synthetic preflight](reports/preflight-9ee.md) is a historical
small test, not the validation of a later source revision. The subsequent
[actual ee528ad test report](reports/results-ee528ad-provisional.md) and
[its path-free data digest](reports/results-ee528ad-provisional.json) describe
602 passing actions at the exact merged revision; their original execution
record deliberately retains the then-pending main-push CI status. The
[final acceptance record](reports/acceptance-ee528ad.md) verifies matching
main CI 10/10 and lint 1/1 with the same unmodified run files.

The actual run used the reviewed **original byte-exact** scripts pinned
by its receipts. For repository inclusion, these scripts were mechanically
Ruff-formatted and specific lint annotations added only to preserve the
original scientific code. The [equivalence record](reports/format-equivalence-ee528ad.json)
pins both original and formatted SHA-256 values and identical complete Python
3.10-target ASTs, including the reference, adapter, numerical policy, case
plans, diagnostics and self-tests. The distributed lock template names the
formatted code; original numerical receipts retain their actual historical
script hashes. Formatting is not a new numerical run.

Lint annotations are deliberately localized, not project-wide rule changes:
import order and otherwise equivalent style suggestions retain the audited
AST; NumPy import follows explicit thread settings; standalone self-tests
use the project's normal assert convention. Unicode math symbols and long
fixed diagnostic strings preserve exact audited literal text. The B023
closures are immediately consumed inside their loop; the two zip operations
use fixed-length profiles or deliberately adjacent unequal-length slices.
The fixed read-only Git subprocess is never a shell command and the broad
top-level exception capture preserves a failed run record. No rule is
disabled for existing production code.

## Files and independent implementation

- `nonlinear_reference.py`: pure NumPy nonlinear dry hydrostatic equations.
  Independently implements Gaussian nodes/weights, a normalized dense
  Legendre basis and gradients, weak spherical vector curl/divergence,
  the two vertical hydrostatic/adiabatic discretizations and nonlinear fluxes.
  It neither imports OpenLBM nor reads production linear operators or matrices.
- `adapter_preparation.py`: public boundary only. Checks dimensions, axes,
  effective basic-state fields and packing; native harmonic and vector
  identities are compared with independent analytic columns and discarded.
  Reconstructs the effective basic state independently. Native physical
  `apply_operator(h)` is called once per direction; no Krylov solution, forcing
  conversion, steady pin, or native SHT/G/W provides the oracle result.
- `fd_runner.py` and `manifest_template.json`: exact source/library lock,
  predeclared suite and direction parameters, epsilon sweep and validation,
  atomic incremental checkpoints and full numerical evidence. No network,
  automatic build, job submission, or external data.
- `selftest_reference.py`, `selftest_adapter.py`, `fd_runner.py --self-test`,
  `selftest_checkpoint.py`: independent analytic identities, synthetic
  boundary/known polynomial tests and literal entry-gate/fault checks.
- `summarize_run.py`: read-only path-free summary of the full run; verifies
  per-case array checksums if explicitly requested. Summarizing evidence
  cannot promote a failed/incomplete test.
- `reports/`: compact preflight summary and machine-readable audit of all
  attempts, including failed order classifiers. Full raw run JSON and NPZ
  arrays belong in a separate experiment archive, not in Git.

The names of the reference and adapter files preserve the independently
reviewed source bytes. They are verification code, not a production runtime
dependency, and do not need to be installed in the wheel.

## Requirements and quick tests

Use Python 3.10+ with NumPy (the project runtime dependency). From the
repository root, the first four commands do **not** need a native build,
legacy model, observations, scipy, or an imported OpenLBM package:

```sh
python -B validation/nonlinear_fd/selftest_reference.py
python -B validation/nonlinear_fd/selftest_adapter.py
python -B validation/nonlinear_fd/fd_runner.py --self-test
python -B validation/nonlinear_fd/selftest_checkpoint.py
python -B validation/nonlinear_fd/fd_runner.py --plan smoke
python -B validation/nonlinear_fd/fd_runner.py --plan core
python -B validation/nonlinear_fd/fd_runner.py --plan quadrature
```

Use a fresh process and set BLAS/OpenMP threads to 1 for reproducible small
tests (the FD entry itself sets them before importing NumPy). Direct
reference/adapter self-tests may also run with those variables set beforehand.
Quick tests are suitable for routine CI with an independently installed NumPy;
full numerical FD should be an explicit reviewed-build task, not an
unbounded install-time or default pytest behavior.

## Reproduce a scientific run on a verified build

1. Use a fresh, clean, exact source checkout at the **reviewed commit**, not
   moving `main`. Record `git rev-parse HEAD` and `git rev-parse HEAD^{tree}`.
   Build and independently verify the native library, ideally a portable
   Release build without host-specific ISA optimization; record compiler,
   configure arguments, options, native tests and build logs. Follow the
   normal project build instructions. On Windows the library is a DLL, on
   macOS a dylib, on Linux a shared object. No CI or test verdict is inferred
   from the existence of a library.
2. Produce an external **build record JSON** containing the actual
   `git_commit`, `git_tree`, `native_sha256`, a nonempty `toolchain` string
   and `build_options` object. Keep hashes of configure/build/native-test
   logs and CMake cache, exact recipe and test results. The record is trusted
   build-provenance evidence, not a cryptographic proof that an arbitrary
   binary came from a given source tree.
3. Copy `manifest_template.json` to a new external experiment directory.
   Fill exact absolute local repository, shared-library and build-record
   paths, 40-character commit/tree and 64-character SHA-256 checksums for
   the verified library and record, and the exact independent oracle,
   adapter and runner bytes. The template supplies hashes for these code
   files at the present revision; recheck them. Set
   `ready_after_pr_review: true` only after independent source/build review
   and authorization for the run; leave the physical policy unchanged.
   Select one suite. Do not place output or temporary files in the locked
   source checkout. If validating a commit earlier than the verification
   scripts, execute those scripts from a separate directory/checkout.
4. Use a fresh Python environment with the project runtime dependencies, not
   an editable import hook that shadows the reviewed source. The runner
   directly imports the tracked Python package at the locked source root and
   explicitly selects the locked native library. It verifies source blob
   hashes and rejects unexpected untracked/ignored package modules and
   bytecode. It does not delete stale cache files; use a fresh checkout.

   Example command (fill the local paths):

```sh
python -B validation/nonlinear_fd/fd_runner.py \
    --execute --manifest /absolute/approved_smoke.json \
    --output /absolute/new_smoke_result_directory
```

The output directory must not already exist. Every case is bounded to low
triangular degree by the adapter, with single-thread process settings and
64 MiB preconditioner budget (physical application does not call the
preconditioner). The runner checks the public default SI constants and sized
ABI, independent scalar/vector conventions, matching grid, actual effective
base, and explicit damping; a mismatch fails closed. It rechecks source and
hashes after calculation. The script cannot check that all PRs were reviewed
or establish approval itself.

The original manifest-based suites below and their recorded reports concern
Simmons–Burridge and legacy midpoint. The separate optional AS nonlinear
reference `as_reference.py` is exercised by
`pytest tests/test_arakawa_suarez.py`; it uses the independent harmonic basis,
Exner column formulas, two fixed adjacent central-difference steps, and a
resolved cubic-term drift check. The additional
[`tests/test_historical_hdiff.py`](../../tests/test_historical_hdiff.py)
combined AS + `historical_shifted` test uses an independent nonlinear FD
reference with integer-power momentum rates, both sigma storage orders and
adjacent Richardson comparisons (per-block relative L2 tolerance 1e-7).
Those default-constants synthetic tests are supplemented by a separate
custom-constants holdout in `tests/test_historical_hdiff.py`: two explicit
SI constant sets paired with different model settings (T3/power-2 and
T7/power-4, not a full factorial), four unequal sigma layers in both storage orders,
strong asymmetric wind, temperature and pressure basic states, distinct
per-layer damping, and degree-power historical momentum diffusion. Its six
directions and five fixed central steps exercise all four adjacent Richardson
pairs on independent weighted grid RMS, grid maximum and spectral maximum.
It checks resolvable mixed-direction cubic drift as well as the linear error.
Each paired case includes a bandlimited base and a separate nonbandlimited
raw-grid hybrid. The latter adds resolved-on-the-grid but out-of-target
zonal order m=T+2 independently to wind, temperature and log-pressure.
The independent oracle retains raw wind/temperature residuals while
projecting vorticity, divergence and **log(Pa/p_ref)** to the target modes.
Projecting Pa first then taking log is a deliberately wrong negative
control; discarding all raw residuals is another. Both must fail strongly.
At fixed raw wind/temperature, removing only the high-order raw log-pressure
changes the absolute grid pressure but not its represented log-pressure
gradients; every directional model tangent is checked for this invariance.
This tests the raw-grid pressure-gradient contract, not an orography term
or finite-amplitude pressure diagnostics.
The independent dense spherical/Exner equations use supplied radius,
rotation, gas constant and heat capacity. Gravity cancels in these flat dry
hydrostatic pressure-coordinate equations, and changing the log-pressure
datum `p_ref` at fixed physical basic-state Pa changes no derivative; the
tests check both invariants separately and the actual default initialized
surface pressure. The fixed Richardson gate uses the existing per-variable
dimensional floors and relative tolerance 1e-7; the separate invariance gate
uses those floors and relative tolerance 2e-10. None is fitted to an old
numerical result.
These are synthetic regression tests, not an extension of the immutable
ee528ad 602-action report, coverage of every possible constant set, or
a validation of complete finite-amplitude `LegacyTintgrDry(historic_ke=True)`
trajectories against the old executable.

Run smoke first and inspect its status and term-level results. Then use
separate locked manifests for core and quadrature:

| Suite | Cases | Directions | Coverage |
|---|---:|---:|---|
| smoke | 5 | 50 | T3L3 rest, stratified, zonal, asymmetric and representable-raw; isolated sparse real/imaginary and mean harmonics |
| core | 84 | 504 | T3L3 + T7L5; both sigma orders and vertical schemes, damped and undamped, all five base paths; four explicit diffusion/order controls |
| quadrature | 8 | 48 | T3/T7 zonal and asymmetric on cubic-oversampled / doubled grids; fixed common epsilon comparison |

Historical portable Linux single-core runtime: smoke 10.110 s / 200056 KiB
peak RSS, quadrature 12.238 s / 217864 KiB. These are from the preflight
runner before incremental checkpoints, not performance guarantees. Core is
larger; allocate minutes, 2 GiB available memory and at least 1 GiB free
experiment space for the full JSON, per-case checkpoints and NPZ arrays.
Actual core time/RSS must be measured, not assumed. The revised incremental
checkpoint strategy prevents repeatedly rewriting the total growing report
on successful directions. This intentionally bounded reference is not a
large-T performance test, a simulation, or a lab dataset workflow.

## Physics and acceptance

The independent oracle evaluates only the declared dry hydrostatic
nonlinear equations on synthetic physically representable states. It uses
relative vorticity and divergence with exactly zero global mean, absolute
temperature and absolute log surface pressure in the basic state, and direct
spectral perturbation log pressure `pi` (dimensionless, not Pa). Fixed base
temperature reference and physical damping are explicit. Constant additive
forcing has zero derivative and does not enter this check; the base need not
be stationary. Uniform pi is a physical null only when pi damping is zero.
The steady pressure pin is never applied.

Check each native `L(h)` against

```text
D_e F(B)[h] = (F(B + e*h) - F(B - e*h)) / (2*e)
```

for epsilon `0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.001, 0.0003,
0.0001, 1e-5, 1e-6, 1e-7`. Compare Gaussian area × actual layer thickness RMS
and independent grid Linf (area-only for pi), using the same SI quantities.
No mixed-unit sum of coefficients is an acceptance norm. The policy uses
absolute + relative error bounds, with relative tolerance 1e-7 and absolute
floors 1e-18 s^-2 for vor/div, 1e-12 K/s for T and 1e-14 s^-1 for pi.
Near-zero reference relative errors are undefined; the absolute floor still
applies. Require two adjacent epsilons simultaneously passing every field
and same-convention pressure mass check, not the best separate epsilon for
each variable. Cancellation estimate is a nonrigorous reliability heuristic.

Independent analysis gives polynomial degree ≤3, with cubic terms only in
vertical momentum transport, vertical temperature transport and adiabatic
conversion. Let `C3` be the cubic coefficient independently derived from h.
Centered differences satisfy
`D_e1 - D_e2 = (e1^2 - e2^2) C3`.
For genuine resolved cubic effects, use the cubic-bearing terms separately
and test the analytic vector identity, relative RMS/Linf ≤0.1, signal >10
times cancellation estimate and measured order 1.5–2.5. Mixed directions
must resolve at least one nonzero cubic triplet. Analytically zero C3 must
**not** be required to exhibit order two. The degree≤2 remainder and raw
total difference minus predicted cubic are still checked against the
original summed field budgets. Full total FD-versus-native comparisons
remain unchanged. The historical v1/v2 failed order-classifier attempts
and v3 correction are recorded transparently in the preflight report.

The pressure mass diagnostic compares the same projected convention,
including the nonsteady product term
`psbar * (L_pi(h) + h_pi * F_pi(B))`. It is a consequence of fieldwise
pressure-tendency agreement, not independent proof of mass conservation.
Archive raw/unprojected flux and projected mass imbalance separately, with
damping and projection masks. Do not force a zero projected mass tendency
for arbitrary nonlinear exp(pi), projected products or a damped model.

## Evidence, interruption and audit

- `run.json`: final complete original-schema report, exact provenance and
  source/build hashes, case parameters, effective-base checks, all epsilon
  sweeps, per-term/mass/analytic-order diagnostics. Status pass only when
  the whole selected suite, including quadrature comparisons, passes.
  Exit 0 is pass; exit 2 is gate, execution or numerical failure.
- `<case_id>.npz`: exact requested/effective B, readbacks, axes, directions,
  native L once per direction, all FD values, analytic C3 and separated
  cubic-bearing / noncubic curves. Full-file SHA-256 in run.json.
- `checkpoint/header.json` and `checkpoint/case-*.json`: independently
  atomic partial case records, not a pass. On an observed numerical failure
  the complete current report is also written immediately. On success the
  final complete report is identical in numerical content and JSON schema
  to the earlier implementation. A caught exception emits a failed final
  record; hard interruption can leave partial shards. To inspect these
  without resuming, importing or calling OpenLBM:

```sh
python -B validation/nonlinear_fd/fd_runner.py \
    --recover-checkpoint /absolute/interrupted_run > partial.json
```

  Recovery always labels its output partial, even if all persisted cases
  happen to pass. It never declares a final input-lock assertion. Do not
  overwrite the original output or resume it implicitly.

For public reporting, derive the compact **path-free** digest:

```sh
python -B validation/nonlinear_fd/summarize_run.py \
    /absolute/finished_run/run.json --verify-arrays --require-pass > summary.json
```

The digest includes original input/runner hashes, raw JSON hash, actual
case/direction counts and failures, both selected adjacent point errors and
relative/absolute metrics, resolved order and mass/quadrature summaries,
and per-case array hashes. It does not copy private paths or arbitrary
runtime text. The command deliberately rejects incomplete execution; keep
original failure and checkpoint artifacts. For historical failed completed
attempts omit `--require-pass` to emit an explicitly failed summary.
Use the raw full JSON and NPZ archive for independent verification; a digest
does not replace them. Compare later commits only with a newly locked run.
Never silently retune epsilon, tolerance, masking or cases after a failure.

The [equation document](../../docs/equations.md) also records the limitations
of the dry linear model, legacy formulation/configuration differences, and
the primary literature. Steady/pinned convergence, IMEX temporal accuracy,
old executable agreement and published Fu/other case reproduction are
independent scientific validation tasks, not claims made by this suite.
