# Explicit historical dry TINTGR comparison

This public driver provides a reproducible Slurm-reference execution entry
point for two fixed heating-only classic dry T21L20/T42L20 cases, using genuine
old runs and independent review. A separate [actual measured snapshot](measured-historical-dry-e0355b10.md)
reports the historical dry TINTGR comparisons performed in private cloud
compute. That study does not release the restricted reference archive or
supply actual Slurm accounting. The public driver still requires its own
registered Slurm evidence as described below. Synthetic tests exercise
new-model mechanics and rejection controls only; they are not old model runs.

This procedure is separate from the established modern SB/IMEX comparison
in [README.md](README.md), which remains unchanged. In particular the original
schema-2 registration still contains modern numerical-method identifiers
`vertical_scheme=0`, `hdiff_momentum_mode=0` and the two modern startup labels.
Those identify the registered same-input *reference convention*, not the
numerics executed here. Do not edit those manifest fields to select a scheme.
The separate driver records both the original registration configuration and
an explicit actual `historical_dry_ke` configuration. The default OpenLBM
strict dry linear operator and modern time integration are unchanged.

## Actual old reference (mandatory for both cases)

1. Collect authorized *actual* old classic dry model output from a Slurm compute
   node. Do not run calculations on the cluster login node. Follow the
   [schema-2 dry reference contract](dry-reference-contract.md) including zero
   raw basic Q, exact classic 3K+1 heating input, zero actual Q daily history
   and terminal GA/GB Q (and QL where present), complete old run log, exact
   original/executed SYSIN, source/build/executable identity, and raw U/V/T/Ps.
   A wet basic-state run with thermal-only forcing is not a dry reference.
2. Perform *exact-reference* registration with that case's new dry schema-2
   ledger using the existing `register_manifest.py`, not a local-only
   registration or the old historical non-dry ledger. The driver revalidates
   hashes, exact Q readback, raw GT3 records/clock/units, actual input/forcing
   correspondence and raw-to-reference NPZ parity. Keep the ledger in the
   authorized archive and fill all paths as explicit absolute paths.
3. Obtain actual accounting for the exact old model allocation, from the
   authorized scheduler. For example the operator can capture the primary
   allocation row with `sacct -n -P -X -j "$OLD_JOB_ID" --format=JobIDRaw,State,ExitCode,NodeList`.
   The accounting file must contain a unique matching primary allocation,
   `COMPLETED`, `0:0`, on the exact single compute node recorded in the actual
   receipt (`slurm.job_id` and `slurm.node`). A retrieval/collector job, a batch
   substep, a failed or cancelled allocation, or a fabricated receipt cannot
   substitute for the actual old model allocation.
4. Have an independent reviewer inspect the source/build and runtime
   evidence, raw input/output and scheduler accounting. Keep their JSON
   attestation and the captured `sacct` output as private archive files.
   The attestation is **not** something either comparison program generates.
   It requires the following exact fields, filled only after real verification:

   - `schema`: `independent-actual-old-dry-review-1`
   - `status`: `passed_independent_actual_old_dry_reference` (only after pass)
   - `case`: the exact fixed case (`T21` or `T42`)
   - `reviewer`: independent reviewer identity
   - `old_slurm_job_id`: actual primary allocation ID, as a string
   - `accounting_sha256`, `reference_ledger_sha256`: pinned actual file hashes
   - `old_artifact_sha256`: the entire old artifact hash map from the existing
     registered `legacy_compare.py` preflight (its `hashes` object excluding
     only the new OpenLBM `native` hash), including any supplied sidecars
   - `checks`: an object with exactly the following keys, all Boolean true
     only if independently confirmed:
     `independent_old_source_build_reviewed`,
     `actual_scheduler_completion_reviewed`,
     `actual_zero_q_input_history_restart_reviewed`,
     `actual_raw_clock_and_units_reviewed`.

   Evidence and attestation files must remain under the authorized archive
   root. The driver verifies exact consistency and pins the review and
   accounting bytes. It cannot cryptographically establish the human
   reviewer's identity or authenticate a copied scheduler output. The
   actual operator and independent reviewer must establish those facts;
   do not synthesize a successful receipt, ledger, review or accounting file.

## New-model execution

Use a clean committed checkout containing this driver and the current
historical API, with no stale Python bytecode, a neutral Python environment
without an editable redirect to another checkout, and a separately built
native artifact. Register that checkout/tree and native bytes. Separate hashes
alone do not establish that a binary was built from that source. Provide the
actual successful configure/build log, its SHA-256, and a private independent
native-build review with the following exact fields:

- `schema`: `independent-openlbm-native-build-review-2`
- `status`: `passed_actual_openlbm_native_build_review` only after actual review
- `reviewer`: independent reviewer identity
- `native_sha256`: SHA-256 of the actual build output, matching registered library
- `build_log_sha256`: SHA-256 of the actual successful configure/build log
- `native_source_git_objects`: map of `cpp`, `CMakeLists.txt`, `Makefile`, and
  `pyproject.toml` to the exact respective Git tree/blob IDs from the source used
  to build the artifact (`git rev-parse HEAD:cpp HEAD:CMakeLists.txt HEAD:Makefile HEAD:pyproject.toml`).
  CMake derives its native library version from the project metadata (or a
  supplied build override), so the complete `pyproject.toml` object is a build
  input, not an optional Python-only change.
- `actual_native_version`: exact version string independently observed from
  the actually built library's version API, matching the one literal
  double-quoted `[project].version` in the source, not merely the intended
  release or a configure option.
- `checks`: an object of Boolean true for each confirmed observation exactly
  named `actual_clean_source_and_build_config_reviewed`,
  `actual_successful_build_log_reviewed`, `actual_built_artifact_hash_reviewed`,
  `actual_native_version_matches_project_reviewed`.

This independently reviewed build provenance allows reuse after Python-only
or documentation-only commits provided these native build inputs remain
identical, including the complete version-bearing `pyproject.toml`. The v1
attestation is deliberately no longer accepted: independently review the
actual build and version under v2 rather than relabeling an old review. A
new version or other native build-input change requires matching actual
build evidence. The actual imported Python package version and loaded
library's native version must equal the registered source project version;
version overrides cannot evade this check. The reviewer must also confirm
actual compiler/configure/build options, dependencies and the relationship
between successful output and artifact bytes; the driver checks the exact
evidence pins and source objects,
not the reviewer's identity or an untrusted build log's authenticity. Both
native-build evidence files reside in the authorized private archive.

Use only an authorized Slurm allocation or the existing restricted, single-CPU, 2 GiB
real WSL2 mode (see [README.md](README.md)); WSL archive files and output
must be on local ext4. No computation on a login node.

Run the following from the exact registered source checkout, using actual
private files and independently pinned hashes:

```sh
python -B examples/legacy_comparison/historical_dry_compare.py \
    --manifest "$REGISTERED_MANIFEST" --archive-root "$PRIVATE_ARCHIVE" \
    --reference-ledger "$EXACT_DRY_LEDGER" \
    --old-review "$ACTUAL_REVIEW" --old-review-sha "$REVIEW_SHA256" \
    --old-accounting "$ACTUAL_SACCT" --accounting-sha "$SACCT_SHA256" \
    --native-build-review "$BUILD_REVIEW" --native-build-review-sha "$BUILD_REVIEW_SHA256" \
    --native-build-log "$BUILD_LOG" --native-build-log-sha "$BUILD_LOG_SHA256" \
    --execution-mode slurm
```

Without `--execute` the program only validates the actual reference and
source/content provenance. It does not import/load OpenLBM, advance a model,
write an output directory, or report scientific equivalence. Keep its printed
receipt private. For actual execution append `--execute --output "$NEW_OUTPUT"`
where the fresh, absolute output directory is outside both the archive and
source checkout. `--execution-mode wsl` is available only under the preexisting
strict WSL2 runtime restrictions. Repeat separately for each fixed case.

For an actual `--execute` run, start a fresh process with either:

- `OPENLBM_SIMD` unset or exactly `auto` for the **current default dispatch
  policy** (which enables AVX2+FMA analysis panels on AVX2+FMA hardware and
  leaves them inactive on non-AVX2+FMA hardware), or
- `OPENLBM_SIMD=avx2-fma-legacy` for **explicit historical default
  reproducibility** (selecting the pre-promotion non-panel AVX2 path used in
  earlier measured snapshots such as `e0355b10`, and retaining the pre-promotion
  non-panel `LegacyTintgrDry` checkpoint fingerprint).

Other values—including forced `sse2`, explicit `avx2-fma-panels`, opt-in
`avx2-fma-packed`, empty strings, and mismatched case—are rejected before
importing OpenLBM. The driver checks this request before importing OpenLBM and
reads the loaded native panel-status (and packed-status) API before and after
integration. An unavailable panel query, active opt-in packed analysis, active
panels under `avx2-fma-legacy`, or any status change during calculation
invalidates the run. The `historical_simd_runtime` receipt records
`OPENLBM_SIMD` (JSON `null` when unset, `"auto"`, or `"avx2-fma-legacy"`),
`policy` (`"default"` or `"historical_legacy"`), `avx2_analysis_panels_enabled`
(the actual observed native panel status), and `avx2_analysis_packed_enabled`
(`false`). This identifies the dispatch *policy* and panel status, not the
CPU's complete instruction set or a measured old/new agreement. Reference-only
preflight does not load the native library or claim this check.

The new run explicitly uses the public `DryLBM` and
`openlbm.legacy_tintgr.LegacyTintgrDry` APIs: Arakawa–Suarez vertical scheme,
historical shifted momentum diffusion, fourth-order horizontal damping
(order parameter 2), case-specific e-folding and Rayleigh/Newtonian profiles,
registered physical constants, raw basic state, transient-only resources,
heating-only packed forcing, `historic_ke=True`, and 1000-day implicit vertical
mixing in vorticity, divergence and temperature. This is the historical
finite-amplitude dry *discrete-time compatibility* path, not an assertion
that historical KE is part of the strict linear operator. The program checks
native config, grid axes (Gaussian lat/lon and weight registration tolerances,
exact full/half sigma), damping, exact raw basic state readback after north-to-
south axis reversal, and nonzero exclusively thermal packed forcing. It locks
source and helper bytes, actual imported package modules, native artifact and
input/reference bytes before and after the calculation.

Both bootstrap stages are counted via actual `apply_operator` calls. The
actual public daily averages have the following fixed clock:

| Case | Step | Days | Nominal updates | Actual operator calls | Daily sample count |
| --- | --- | --- | --- | --- | --- |
| T21 | 2400 s | 30 | 1080 | 1082 | 35 first day, then 36 |
| T42 | 1200 s | 12 | 864 | 866 | 71 first day, then 72 |

The first-day counts are not a full day of samples. Daily labels are the
nominal noon midpoints; duration is actual count times step. Output fields
are the dry response in canonical archive order (surface-to-top, north-to-
south, increasing longitude), U/V in m/s, T in K and physical surface
pressure *anomaly* in Pa. Old raw pressure in mb is multiplied by 100 exactly
once by the existing raw decoder. Historical daily physical pressure anomaly
is independently accumulated by the time integrator; it is not equivalent to
multiplying the averaged log-pressure anomaly by the basic pressure. No
absolute or sea-level pressure is substituted.

## Outputs and decision limits

The private output directory contains `old_primary.npz`, `new_daily.npz`,
`packed_forcing.npz`, `primary_metrics.csv`, and `run.json`. The metric CSV is
computed independently by `primary_metrics.py` (Gaussian area, sigma-layer
thickness, actual day duration weighting; global/East Asia, daily/all-days,
per-level and total diagnostics). It includes SI RMSE, bias, absolute and
normalized L-infinity, relative L2 and centered weighted spatial/temporal
anomaly correlation. Constant-field correlations and zero-reference relative
errors are undefined, not treated as passing values.

A fixed and deliberately non-release aggregate screening gate requires for
**each** of the four global all-days primary fields U/V/T/Ps:

- relative weighted L2 strictly less than `1e-3`;
- weighted anomaly correlation at least `0.999999` (defined).

The combined U/V/T uses sigma thickness/time; pressure uses area/time. The
run receipt retains all four gate metrics and full output hashes. A metric
failure still saves the actual outputs and returns exit status 2. A preflight
or runtime error fails with no completed-run receipt. The gate is not a proof
of scientific equivalence, a validation of other settings, an assertion that
local or per-day discrepancies are negligible, or a release approval. Review
all diagnostic rows, independent operator checks and the genuine old runs for
**both cases** before changing that status. No old data, source, executable,
private review, or fabricated old-run results belong in this repository.

## Optional stratified numerical review

The four global screen values are not a check of every regional, daily or layer
response. After **each** genuine completed T21/T42 comparison, you can inspect
the full existing CSV without re-running the model. The separate standard
library tool below accepts either a screen pass or a screen failure. It does
not change the driver, make an old reference or approve a release.

Prepare a private **design JSON before inspecting the results**. Record its
SHA-256 independently (e.g. in a dated reviewed experiment plan). The tool
checks that exact pin; it cannot authenticate when a design was approved or
whether the limits are scientifically appropriate. Use exactly these keys:

- `schema`: `dry-strata-design-2` for a new design; `case`: `T21` or `T42`; `days`: 30 or
  12 respectively; `sigma`: the exact 20 distinct surface-to-top full sigma
  levels from the **approved input**, not levels inferred from the CSV.
- `reference_ledger_sha256`: the approved exact-reference ledger hash;
  `rationale`: how observed reference precision, repeatability and the
  scientific question justify the chosen thresholds. Do not use the
  model discrepancy itself to set a tolerance.
- `limits`: use `null` for **diagnostics only**. For a gated numerical
  review supply four objects, keyed by `u`, `v`, `T`, `ps_Pa`. Each
  requires `units` (`m s-1`, `m s-1`, `K`, `Pa`, respectively),
  `weak_reference_rms_at_most`, `weak_reference_linf_at_most`,
  `weak_reference_anomaly_rms_at_most`,
  `rmse_at_most`, `absolute_linf_at_most`,
  `relative_l2_at_most`, `normalized_linf_at_most`, and
  `correlation_at_least`. There are **no default acceptance numbers**.

Apply both absolute limits in the field's physical units to **every** stratum.
The three independent reference floors serve different purposes. An exact
floor equality is on the weak side. Choose each physical floor and constraint
before inspecting the model differences; no default acceptance floor is
specified:

- Above the **uncentered** reference RMS floor also require in-limit relative
  L2 (RMSE/reference RMS).
- Above the separately preregistered **reference absolute peak** floor
  also require defined, in-limit normalized L∞ (absolute L∞/reference peak).
  A spatially localized response may have low weighted RMS but still a
  scientifically meaningful peak, so RMS weakness does not waive its peak
  error ratio. Conversely, choose the peak floor explicitly rather than
  deriving it from an RMS uncertainty.
- Above the independently specified **centered** reference RMS floor also
  require in-limit centered correlation. The CSV appends
  `reference_anomaly_rms` and `estimate_anomaly_rms` in physical units from
  the existing positively weighted centered arrays. They use a first-sample
  shift before centering, never `RMS² − mean²`. Classification uses the
  reference variability, **not** the minimum of old and new variability.
  If the reference varies and the estimate becomes constant, the stratum
  fails even below the centered floor. If both fields are pointwise identical,
  they satisfy the numerical comparison even when their correlation is undefined.
  The raw correlation remains undefined for constant fields.
- A nonidentical, low-variability reference can be exempt from correlation
  only under the explicit preregistered centered floor. For older CSVs without
  these scales (or an unrepresentable scale), such a decision is **unavailable**;
  the report cannot pass numerical review. A summary CSV cannot establish
  its own authenticity or recover centered variance reliably from raw moments.
  Report absolute errors, the physical reference scales and the original available
  normalized errors. Do not convert an undefined correlation into a 0 or 1.

The original `dry-strata-design-1` is still interpreted exactly as recorded:
it has no independent peak floor, so its RMS floor controls both normalized
metrics. It retains the `dry-strata-report-1` result format and decisions.
Do **not** migrate a previously frozen design after seeing comparison errors.
A version-2 design requires all three floors per field (or `limits: null`
for diagnosis only), never fills a missing one automatically, and returns
`dry-strata-report-2` with separate RMS and peak classification counts.

A tolerance divided by a relative limit is just an algebraic intersection of
two error criteria, not evidence of the smallest physically meaningful signal.
Similarly, using the same weights and weighted centered RMS norm, an error
bound E and reference centered RMS S can guarantee correlation ≥
sqrt(1−(E/S)²) when E<S, but that sufficient bound is not itself
a default variability floor. Select meaningful reference levels independently
and retain all raw metrics, independent physics and raw storage precision
checks; an error within an output rounding bin is no scientific waiver.

With the hashes from the independent design record and verified completed
comparison (the CSV hash is in its run receipt), write a **new private** file:

```sh
python examples/legacy_comparison/stratified_dry_review.py \
    --design "$DESIGN" --design-sha256 "$APPROVED_DESIGN_SHA" \
    --run "$RUN/run.json" --run-sha256 "$VERIFIED_RUN_SHA" \
    --metrics "$RUN/primary_metrics.csv" --metrics-sha256 "$VERIFIED_CSV_SHA" \
    --output "$PRIVATE_OUTPUT/strata-review.json"
```

Checks include run case/method, ledger and CSV digest, completed screen status
and row count. Every expected global and East Asia day/level/weighting
combination (including all-days, sigma-thickness and equal-layer aggregates)
must appear exactly once, with matching units. The JSON separates the original
global screen from `diagnostic_only`, `limits_met`, `limits_not_met` or
`needs_centered_scale_review`; it identifies
the coordinates of worst errors/lowest correlation per field and region,
counts undefined metrics, and lists **all** failed strata with their scales.
A numerical limit failure writes the report and exits 2. Unavailable centered
scales without other failures return 3, never a pass, and are reported even
when a known failure takes precedence. Successful analysis or diagnostics exits 0. On malformed/incomplete input no report is created.
Never infer scientific agreement or provenance from this postprocessor: even
a correctly bound real receipt still requires the original independent checks.
A `synthetic` design is available for tests only and cannot assert a ledger
or official run. No historical reference data is shipped.
