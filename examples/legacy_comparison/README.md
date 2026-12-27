# Historical LBM comparison: dry-only protocol

For the separate, explicitly opt-in historical dry TINTGR API comparison, see
[historical dry comparison](historical-dry-comparison.md). It requires actual
independently reviewed old dry runs and does not modify the modern SB/IMEX
comparison described here. A separate [measured historical dry TINTGR snapshot](measured-historical-dry-e0355b10.md) reports two actual privately executed cases; it is not a public replay archive or evidence for the modern SB/IMEX method.

This is **an experiment template**, not a downloadable historical dataset, a legacy-model implementation, or a guarantee that OpenLBM and older LBM equations are identical. The separate old Fortran program and datasets are not provided or relicensed by OpenLBM's MIT license. Obtain the inputs, historical daily response files, SYSIN and checksum ledger lawfully, review the actual physical setup, and keep filled manifests/field outputs private unless their rights permit sharing. Do not paste credentials into a manifest.

The template preserves the reviewed dry scientific computations, uses the actual Gaussian/sigma coordinates without interpolation, and restricts the input contract to these proposed dry heating-only protocols:

| Case | Truncation/layers | Latitude × longitude | Nominal dt | Days | Historical diffusion e-folding |
|---|---|---|---:|---:|---:|
| T21 winter classic | T21L20 | 32 × 64 | 2,400 s | 30 | 43,200 s |
| T42 summer synthetic heating | T42L20 | 64 × 128 | 1,200 s | 12 | 7,197.12 s |

The prescribed physical constants, explicit damping profiles, extra altitude-dependent historical momentum Rayleigh term, horizontal diffusion normalization, raw basic state, two clock choices and old GT3 header/time conventions are fixed in the code and templates. Consult the companion **legacy comparison methods** for the detailed formulas and unmatched historical AS/leapfrog–Asselin versus modern SB/IMEX discretizations. T42 is synthetic heating, **not** a reproduction of the Fu published experiment. Neither case by itself demonstrates convergence to steady state or verifies all linearizations.

## Dry-only reference status

The earlier heating-only historical runs had nonzero basic-state water vapour.
They are **excluded from all dry-only comparisons**; the old checksum ledger
and recorded CI/source acceptance are immutable historical provenance, not an
approved contemporary reference. Actual strictly dry historical TINTGR runs
for a tested development snapshot are reported separately in the measured
report above; the authorized raw data and private cloud receipts are not
distributed or accepted as Slurm accounting. The current registration schema
still refuses old manifests, old exact-reference ledgers, and missing or
nonzero zero-water evidence.

A new dry historical run must use the same reviewed dry basic U/V/T/Ps, full
and half sigma grid and heating-only forcing, with zero basic and initial water
and no water forcing. Preserve the original run configuration and executable
identity; add only the prescribed private Q verification history declaration.
Archive complete current/previous terminal restart fields and the actual daily
Q diagnostic to verify exact zero; do not publish these internal check arrays.
The receipt must bind the actual executed files, old executable/build audit,
old output and sampling, and actual job identifier. Registration independently
checks raw GT3 basic state, heat-only classic forcing records, Q history and
terminal restart, exact NPZ matches, and source/artifact receipt linkage. A
self-declaration or absent Q array is not evidence. This check establishes
consistency of supplied evidence, not authenticity of an arbitrary third-party
run. No wet atmospheric capability is added to OpenLBM.

Use the [dry-only method](legacy_comparison_method.md) and the current
schema-2 templates. The prior [primary report notice](public-method-ee528ad-certified-results.md)
and [sensitivity notice](T21-sensitivity-appendix-ee528ad.md) record why the
historical reference is no longer accepted. A new exact-reference ledger must
use schema `legacy-lbm-dry-reference-provenance-2` and bind all dry-evidence
file SHA-256 values under each case's `sha256.dry_reference_evidence`.

## 1. Provide legitimate archives and review their schema

Prepare a read-only or otherwise protected copy of your allowed files under one **user-chosen** absolute archive root. No original site, username, remote host or data download is configured. For each case supply:

- A verified-input NPZ (non-pickle NumPy arrays, SI units below).
- The historical native raw, big-endian Gtool/GT3 `u`, `v`, `t`, `p` output records in one directory, with exact historical grid and time labels. The driver checks 1,024-byte ASCII header records, Fortran record boundaries, variable/unit, actual dimensions, daily clock, finite fields and missing sentinels. Raw output `p` is a perturbation in mb, converted to Pa; never use absolute surface pressure or mean-sea-level pressure as that response.
- The original historical SYSIN/configuration provenance file (hash-locked; review its actual parameters independently).
- The new dry reference NPZ. Both T21 and T42 require exact raw-vs-NPZ readback of U/V/T/Ps in canonical SI (including one mb-to-Pa conversion), all native axes, durations/sample counts and noon labels, with explicit mapping. Registration and preflight both verify parity. The decoded GT3 fields remain the reference used for metrics.
- Optional source checksum sidecars (the registration/driver check their contents against the named files). If a selected reference checksum ledger includes sidecar hashes, supply those exact sidecars as well.

The actual copied input archive must conform to this schema. A basic state or forcing prepared for another truncation, level count, time period, pressure convention or physical parameter setting is **not** a replacement. An NPZ's array names do not establish real units. Reconcile units, coordinates and dimensions from legitimate original metadata before registration. Do not guess, silently transpose axes by shape, interpolate different grids, drop masks, or retrofit an unrelated archived output. `keys` maps canonical names to the actual array names in the supplied NPZ; adapt the explicit mapping and matching `input_units` only if necessary. Missing optional redundant fields are allowed only as documented below.

| Canonical arrays | Units | Shape/orientation |
|---|---|---|
| `bs_u`, `bs_v` | m s-1 | K,Y,X, surface-to-top; lat north-to-south; lon increasing |
| `bs_T` | K (absolute) | K,Y,X, same axes |
| `bs_ps_Pa` | Pa (absolute, >= 1 Pa) | Y,X |
| `forcing_vor`, `forcing_div` | s-2 | K,Y,X; all zero in these heating-only cases |
| `forcing_T` | K s-1 | K,Y,X |
| `forcing_dlnps` | s-1 | Y,X; all zero |
| `forcing_ps_Pa_s` | Pa s-1 | Y,X; redundant product of local `bs_ps_Pa * forcing_dlnps`; omitted only for T21 and derived there |
| `sigma`, `sigma_half` | dimensionless | K and K+1; descending full levels, half levels 1..0 strictly bracket each layer |
| `lat_north_to_south` | degrees_north | Y, exact descending Gaussian grid |
| `lon` | degrees_east | X, uniform increasing 0 to <360 degrees |
| `gaussian_weights` | dimensionless | Y, positive Gaussian quadrature (normalized for weighting) |
| `rayleigh_vor_total_per_s`, `rayleigh_div_total_per_s`, `newtonian_T_per_s` | s-1 | K; if present, all three required and checked against prescribed historical rates |
| Physical constants and optional case scalars | see manifest `input_units` (SI) | scalar per optional key, checked against fixed case |

Complete a **private copy** of `manifest_T21.template.json` or `manifest_T42.template.json`:

Include `verified_inputs.keys.bs_q` (`kg kg-1`, exact zero only) and the ten `dry_reference` file entries (`basic_gt3`, `forcing_grd`, `input_manifest`, `original_sysin`, `q_history`, `terminal_restart`, `run_log`, `old_executable`, `old_build_config`, `receipt`). Each entry supplies an authorized absolute archive path and its SHA-256 (computed on registration or compared if supplied). The original SYSIN must have initial perturbations disabled, and the executed SYSIN must be byte-identical except for the appended line ` &nmhist item='Q', file='q', tintv=1, tavrg=1, tunit='DAY' &end`. The immutable receipt must identify a completed strict dry old reference, its actual Slurm job, old executable/build-config hashes (validated against authorized private copies, never executed or published), the recorded input/source audit, all four primary history hashes, exact Q-history and terminal GAQ/GBQ evidence, and exact sample counts and full actual old step log (2 unclocked bootstrap stages and all nominal advances). See [receipt contract](dry-reference-contract.md). Do not manufacture receipts from arrays or declarations; use the actual old run's evidence.


1. Fill user-selected absolute paths for the files/directories named above; set `sha256_sidecar` null only if there is no sidecar. Never use the null placeholders as actual data.
2. Explicitly confirm `rights_and_provenance` (lawful access, independently reviewed units and case configuration, redistribution not assumed) and describe the archive source. If variables use other NPZ key names, change the mapping but never the canonical physical units. The code checks declarations and physical array consistency, not legal rights or the authenticity of a self-declared dataset.
3. Fill the native library path from an independently built, approved OpenLBM source checkout. Register exact native, Python binding, clean Git commit and tree hashes. Optionally fill expected SHA-256 values from your own independent checksum evidence **before** registration; a supplied expected hash is verified, never replaced. This is a source-based C ABI v2 experiment, not an arbitrary installed wheel API compatible with every OpenLBM version. Use a clean checkout with the binding and native implementation that supports the driver symbols and structure layout.
4. Choose `--register-local` for independently prepared local archive bytes or `--expected-ledger /absolute/path/to/approved-reference-checksums.json` to replay the exact checksum-identified new dry reference. The latter compares configuration, constants, projection, startup policy, actual raw/input/reference/SYSIN and applicable sidecar hashes against the chosen ledger, and registers its SHA-256. Exact-reference registration here concerns the historical input/reference bytes and case policy; it does not by itself certify that a different modern source/native build reproduces a completed dry numerical comparison. Merely recording a new file's hash is not verifying its identity against a historical reference. `--register-local` never claims those bytes match a verified new dry reference archive. Use the same approved ledger again at preflight and execution as `--reference-ledger` when exact-reference mode is selected. The default templates deliberately contain no actual archive hashes or paths and no source acceptance assertion.

## 2. Configure the authorized execution environment

Use Python with NumPy and the project's source bindings/native C++ library. Build the exact reviewed OpenLBM checkout on a permitted development/compute machine, using an out-of-tree build and no native architecture tuning. For example (supply your own absolute paths; use one or a few approved cores):

```sh
cmake -S "$CHECKOUT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DOPENLBM_BUILD_STATIC=OFF
cmake --build "$BUILD" --parallel 1
# NATIVE is the actual built shared-library absolute path, not a guessed artifact.
export PYTHONPATH="$CHECKOUT/python" OPENLBM_LIB="$NATIVE" PYTHONNOUSERSITE=1
```

Use only one of these real authorized compute modes. The CLI deliberately checks the allocation/environment; do not spoof variables, bypass checks, or perform heavy work on a shared-cluster login node.

### Allocated Slurm compute node

Run registration and both comparison stages in the genuine scheduler allocation, with `SLURM_JOB_ID`, `SLURMD_NODENAME`, and allocated `SLURM_CPUS_PER_TASK` actually present. Set `native.num_threads` within allocated CPUs (1–4); the template default is 1. Export `ALLOW_LAB_EXECUTION=1` in the submitted compute job only (the historical name simply indicates explicit authorization), appropriate OpenMP/BLAS limits and the source/native paths. Follow site-specific scheduler directives. `registration` and `execution` must both use `--execution-mode slurm`, a user-selected local archive root, and new output directories outside that archive. The script refuses a login hostname. Do not execute the comparison directly on a login node.

### Actual local WSL2 Linux environment

Use a legitimate local copy of the archive and output on WSL2 ext4, not a network archive, `/mnt/c` data directory or a login host. The actual execution must be Linux on a Microsoft WSL2 kernel, single-CPU affinity, single OpenMP/BLAS/NUMEXPR thread, and a 2 GiB per-process address-space cap. This cap is not an aggregate host-memory guarantee. Respect available host resources; do not run simultaneous jobs if insufficient capacity.

Fill `native.runtime_objects` with the actual three local GNU runtime paths (`libstdc++.so.6`, `libgcc_s.so.1`, `libgomp.so.1`) and any expected hashes. The registration pins their actual file hashes. Resolve these names from your trusted built artifact/development environment; do not load an untrusted binary just to inspect dependencies. Set the `runtime_env` strings to match `LD_LIBRARY_PATH`, `LD_PRELOAD` and `MKL_THREADING_LAYER` (empty string for an unset/empty value). The driver checks actual loaded native and runtime objects from the process maps, their hashes, the exclusive GNU OpenMP runtime, and unchanged identity after integration. A mismatched/multiple runtime fails; do not override it blindly.

Example environment inside the actual authorized WSL2 terminal/job script:

```sh
export ALLOW_WSL_EXECUTION=1 OPENLBM_WSL_THREADS=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Set matching declared runtime environment; do not retain an unrelated preload.
# Run each invocation on one explicitly selected available CPU.
ulimit -v 2097152
```

Use `taskset -c "$USER_SELECTED_CPU" "$PYTHON" ...` for registration, preflight and execution. The driver rejects fabricated Slurm context for WSL. You can run `--self-test` without these compute guards because that path uses only small artificial arrays.

## 3. Register → input preflight → explicit integration

Set `SCRIPTS` to this `examples/legacy_comparison` directory, `ARCHIVE_ROOT` to your authorized local data directory, `CHECKOUT` to the approved source checkout, `FILLED_TEMPLATE` to your private user-filled JSON, `LOCK` to a **new** absolute private manifest path *outside* the protected archive, and `RESULTS` to a fresh absolute result directory outside it. On WSL2, all output/manifest parents must be actual ext4 and each command must run with the one-CPU/2 GiB guard above; on Slurm use the genuine allocated compute task. `$PYTHON` refers to the selected Python interpreter, not a package install. `$MODE` is `slurm` or `wsl`, matching the genuine runtime.

```sh
# Before real-data access, review file availability, declared units and lawful rights.
# Example for newly registered local archive bytes:
"$PYTHON" "$SCRIPTS/register_manifest.py" \
  --template "$FILLED_TEMPLATE" --archive-root "$ARCHIVE_ROOT" \
  --checkout "$CHECKOUT" --execution-mode "$MODE" --register-local --output "$LOCK"
# For exact-reference replay, replace --register-local with --expected-ledger "$LEDGER".
# Include --reference-ledger "$LEDGER" in each following invocation for that mode.

"$PYTHON" "$SCRIPTS/legacy_compare.py" --archive-root "$ARCHIVE_ROOT" \
  --manifest "$LOCK" --execution-mode "$MODE"
# Above is input preflight (hashes, arrays, GT3 records and raw/reference parity), no native integration.

"$PYTHON" "$SCRIPTS/legacy_compare.py" --archive-root "$ARCHIVE_ROOT" \
  --manifest "$LOCK" --execution-mode "$MODE" --execute \
  --startup clock_matched --output "$RESULTS"

"$PYTHON" "$SCRIPTS/primary_metrics.py" \
  "$RESULTS/old_primary.npz" "$RESULTS/new_daily.npz" "$RESULTS/primary_metrics.csv"
```

On WSL2 prepend `taskset -c "$USER_SELECTED_CPU"` to each actual command. On Slurm execute the commands inside the allocated task. For an exact-reference registered manifest, supply the same approved ledger with `--reference-ledger "$LEDGER"` to both actual driver invocations. The script refuses changed paths, source/artifact identities or checksums; source paths resolved through symlinks cannot escape the explicit archive root, and raw GT3 files must not be symlinks. The generated private manifest is exclusively created mode 0600; result directories/files have a restrictive per-process umask. Keep both under your authorized account/storage. The template does not save or run anything on a remote machine by itself.

`clock_matched` is the declared primary approximate startup; `zero_clock` requires a separate new result directory and is sensitivity only. The first historical daily mean omits nominal zero (35 or 71 samples), later days use 36 or 72. Reconstruct physical surface-pressure perturbation at every sample using local basic pressure times `expm1(log-pressure perturbation)` before averaging. Do not exponentiate an average. The independent metrics implementation checks exact shared axes, daily labels, durations, Gaussian weights, units and shape; reports bias, RMSE, relative L2, weighted Pearson and other diagnostics, both global and East Asia; includes all-level sigma-thickness and equal-layer aggregates, and per-level area metrics. Whole-column sigma thickness is not true atmospheric mass weighting. Undefined correlation/relative normalization remains blank. The run's finite-step success is not steady-state convergence.

Record the actual source/tree, build/native/binding and runtime hashes, original registered manifest and driver hash, actual packed forcing hash, solver step count, wall time, job/allocation or actual WSL evidence, and output hashes. `run.json` is **private** because it intentionally records host/runtime path and execution context. The paired result artifacts `old_primary.npz`, `new_daily.npz`, `packed_forcing.npz` contain scientific arrays; do not upload them automatically. Keep original result metadata unchanged if a later independent CI/source acceptance record certifies it. Use separate labels and new result directories for sensitivities; same-source CI acceptance is not proof of physical equivalence. No original field arrays or private raw archive data are embedded; the historical reports have been excluded and are not active comparison results.

## 4. Lightweight tests without any historical data or model execution

Run these with Python and NumPy (Git is used only for a tiny temporary synthetic checkout identity fixture):

```sh
python legacy_compare.py --self-test
python primary_metrics.py --self-test
python test_public_template.py
python test_legacy_method.py --driver-dir .
```

Synthetic tests check identity registration (local vs exact ledger), incorrect units/axes and checksum or source mismatches, archive escape/symlink rejection, declared rights, a tiny artificial GT3 record, clock and duration behavior, per-sample nonlinear pressure before averaging, weighted metric arithmetic and invalid weights/axes. The immutable `scientific-source-audit.json` records the earlier reviewed implementation as historical provenance. The new dry input/evidence guards and status notices supersede that archive’s eligibility; the existing metric definitions and historical sampling clock are unchanged. The current metric helper also appends reference and estimate centered RMS columns for the [optional stratified review](historical-dry-comparison.md#optional-stratified-numerical-review). These additions are not certified by the earlier immutable source audit. Narrow lint exceptions retain reviewed scientific syntax and explicit test assertions; controlled `git`/`findmnt` invocations use the prepared trusted environment without shell evaluation. These tests do not validate actual research datasets, run a model, install programs, or prove a scientific result.


### Optional low-memory daily output (not the registered comparison)

For an already configured `LegacyTintgrDry`, the example function in
[`stream_tintgr_daily.py`](stream_tintgr_daily.py) writes the north-first
`u`, `v`, `T`, and physical surface-pressure anomaly `ps_Pa` fields, plus
coordinates and the actual sample counts, durations, and nominal midpoints.
It does not change the default collector or require another dependency.
Use the physical axes already verified for the model. The iterator does not
carry coordinate labels; the writer checks their order and dimensions, not
their provenance.

```python
# From this example directory, with stepper and its validated physical input d.
from stream_tintgr_daily import write_daily_npz

axes = {k: d[k] for k in ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")}
saved = write_daily_npz(stepper, total_days=3, axes=axes, destination="days-1-to-3.npz")
# Resume from both spectral levels AND the previous physical pressure.
# total_days is the absolute end day; the second archive contains only days 4–5.
saved = write_daily_npz(stepper, total_days=5, axes=axes,
                        destination="days-4-to-5.npz", resume=saved)
```

The return value is an in-memory two-level checkpoint; it is **not** stored in
the NPZ. Retain it separately if restart across processes is needed. Archives
contain ordinary uncompressed, C-order NumPy arrays and open with
`np.load(path, allow_pickle=False)`. This example is storage, not an independent
verification that an experiment matches the old model.

**Storage tradeoff.** For D emitted days, K levels and a Y × X grid, the four
float64 fields need about `8 * D * (3*K + 1) * Y * X` bytes. Allow roughly
this much for the temporary per-field NPY files **and** this much for the final
NPZ, plus headers and metadata. The primary-field RAM does not grow with D;
three short clock arrays do. The archive pass rereads the temporary files.
Use `scratch_dir=` to put the temporary member files on another filesystem;
the complete archive is staged in the destination directory. Both directories
must already exist. The writer checks currently reported free space for the
logical uncompressed payload before integrating. That cannot guarantee that a quota or
another writer will not exhaust the disk.

An existing destination (including a symlink) is never replaced. The writer
publishes a complete, closed archive using a same-directory hard link. This
requires hard-link support and is not an fsync/crash-durability guarantee.
Before publication, an error is raised and no partial destination is created.
If cleanup itself fails, the log identifies the private temporary directory
that may need manual removal. A cleanup failure after publication does not
invalidate or erase the completed archive.
