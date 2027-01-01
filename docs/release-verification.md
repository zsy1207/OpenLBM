# Verifying release downloads

Starting with 1.0.1, [the release workflow](../.github/workflows/release.yml) publishes three binary wheels. Each includes the native OpenLBM library.

| Platform | Python | Wheel platform tag |
| --- | --- | --- |
| CentOS 7 and Linux x86-64 with glibc 2.17–2.27 | CPython 3.10–3.13 since 1.1.0, 3.10–3.12 in 1.0.1 | `manylinux_2_17_x86_64.manylinux2014_x86_64` |
| Linux x86-64 with glibc 2.28+ | 3.10+ | `manylinux_2_28_x86_64` |
| Windows x86-64 | 3.10+ | `win_amd64` |

GitHub Releases also include clean source archives (`openlbm-<version>.tar.gz` and `openlbm-<version>-src.tar.gz`), a unified `SHA256SUMS.txt` checksum manifest, and SLSA build provenance attestations for every tarball, wheel, and `SHA256SUMS.txt`. Earlier releases created before this workflow was enabled (including `v0.1.0`) do not include these binary wheel, checksum, or provenance assets.

For **1.0.1**, PyPI applies the CentOS 7 wheel's Python 3.10–3.12 range to the entire release. For that release on Python 3.13 or newer, use the verified Windows or glibc 2.28+ wheel directly. Starting with **1.1.0**, the modern wheels and sdist are published first so the CentOS 7 limit stays specific to its wheel.

## Linux (bash)

Verify both file integrity and SLSA provenance before installing the binary wheel or building from a source archive:

```bash
# Set the target release tag and version (for workflow-generated releases, e.g. v1.1.0 / 1.1.0)
TAG="vX.Y.Z"
VERSION="${TAG#v}"
WHEEL="openlbm-${VERSION}-py3-none-manylinux_2_28_x86_64.whl"
# For CentOS 7, check the version table above and select this wheel.
# WHEEL="openlbm-${VERSION}-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"

# Download all release assets (including the GNU runtime corresponding source)
gh release download "${TAG}" --repo zsy1207/OpenLBM

# Verify SHA-256 checksums for all downloaded release files
sha256sum -c SHA256SUMS.txt
sha256sum -c GNU-RUNTIME-SHA256SUMS.txt

# Verify SLSA build provenance attestations with GitHub CLI
gh attestation verify "${WHEEL}" --repo zsy1207/OpenLBM
gh attestation verify "openlbm-${VERSION}.tar.gz" --repo zsy1207/OpenLBM
gh attestation verify "openlbm-${VERSION}-src.tar.gz" --repo zsy1207/OpenLBM
gh attestation verify SHA256SUMS.txt --repo zsy1207/OpenLBM
gh attestation verify GNU-RUNTIME-SHA256SUMS.txt --repo zsy1207/OpenLBM

# Install the verified binary wheel directly (no C++ compiler required)
python3 -m pip install "${WHEEL}"
openlbm info -T 7 -L 5
```

Both Linux wheels use the same GNU OpenMP runtime. The GitHub Release includes the corresponding upstream AlmaLinux source RPM, checksum manifest, signature log and provenance. The workflow verifies the upstream RPM and attests its checksum manifest.

PyPI Trusted Publishing is a separate tag-push-only job after successful GitHub Release creation, gated by the protected `pypi` environment. The stage-job summary identifies the four PyPI distributions (three wheels and one sdist) and their digests. A manually dispatched release workflow only builds and stages assets. Publishing never includes the Git source archive or GNU source RPM.

PyPI uses the first upload to populate release metadata, including the Python range shown for every file in the package index. The workflow checks each file's `Requires-Python` before staging. After approval, the same job uploads the Windows wheel, modern Linux wheel and sdist first. It uploads the CentOS 7 wheel separately once that first upload succeeds. Both uploads use the same approved manifest and Trusted Publishing.

## Maintainer: review an exact staged release before publication

For tags using the protected-release workflow, configure a repository environment named
`github-release` with at least one required **named user** reviewer before pushing a release
tag. An absent or automatically created empty environment is not accepted. The workflow
checks the protection configuration before handing off the assets and again after
the deployment review. The existing protected `pypi` environment is still required separately.

1. Complete the version's source, scientific, numerical and performance acceptance before
   creating its version tag. The tag-push workflow builds, verifies and stages the actual
   distributions without creating a GitHub Release or publishing to PyPI.
2. Download the same run's staged release artifact (including `RELEASE-APPROVAL.json`) and
   verify the exact candidate bytes. Run the final scientific and performance acceptance
   against those staged wheels. Each **Verify staged** job downloads both sealed artifacts,
   verifies the file hashes and identical PyPI subset, then installs one exact wheel
   in isolation. It runs I/O, AIM, linearity, solver, time integration, Gill response,
   dense reference and T42L20 performance tests. Review the results and match each job's
   digest to the stage summary. Wait for every required job to pass.
3. In **Review deployments** for that run, the authorized reviewer chooses `github-release`
   and explicitly approves with the exact comment printed in the stage-job summary:
   `openlbm-release-sha256=<the printed digest>`. Do not approve before accepting the
   candidate. For a personal repository with GitHub's **Prevent self-review** setting
   disabled, a named owner-reviewer may perform this distinct manual approval; it is never
   inferred from pushing the tag. If the setting is enabled, a separate eligible reviewer
   is mandatory. See [reviewing deployments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/review-deployments).
4. The publishing job checks the official deployment approval history, the exact manifest
   SHA-256, the full staged asset inventory, run and attempt, environment protection and
   the tag's tested commit before emitting attestations or creating the GitHub Release.
   PyPI still requires its own protected approval and checks the published GitHub asset
   digests before upload.

This is a same-run gate, not cross-run candidate promotion. The source tag and, in a public
repository, Actions artifacts may be visible before approval; they are not an official
GitHub Release or PyPI publication. The workflow does not independently certify scientific
accuracy; the authorized reviewer must inspect the relevant exact-candidate evidence.
If review is rejected, the run is deliberately blocked, even if there is also an approval
record. A publish-only rerun cannot reuse an earlier attempt's seal; a fresh full build
requires review of its new manifest and exact bytes. Do not move an existing tag or replace
published files to work around a failed gate. If protection is unavailable or a rejection
prevents a retry, stop and arrange an explicitly approved release recovery rather than
bypassing review.

## Partial downloads

If you downloaded only a subset of files alongside `SHA256SUMS.txt`, pass `--ignore-missing` to `sha256sum`:

```bash
sha256sum --ignore-missing -c SHA256SUMS.txt
```

## Windows (PowerShell)

Download the Windows binary wheel and `SHA256SUMS.txt`, verify the SHA-256 checksum and SLSA build provenance, and install with no MSVC installation required:

```powershell
# Set the target release tag and version (for workflow-generated releases, e.g. v1.1.0 / 1.1.0)
$Tag = "vX.Y.Z"
$Version = $Tag.TrimStart("v")
$Wheel = "openlbm-$Version-py3-none-win_amd64.whl"

# Download the Windows wheel and checksum manifest
gh release download $Tag --repo zsy1207/OpenLBM --pattern $Wheel --pattern SHA256SUMS.txt

# Verify the SHA-256 checksum against SHA256SUMS.txt
$Match = Select-String -Path SHA256SUMS.txt -Pattern "\s+$([regex]::Escape($Wheel))$"
if (-not $Match) { throw "No checksum entry found for $Wheel in SHA256SUMS.txt" }
$Expected = ($Match.Line -split "\s+")[0].ToLowerInvariant()
$Actual = (Get-FileHash -Algorithm SHA256 -Path $Wheel).Hash.ToLowerInvariant()
if ($Actual -ne $Expected) { throw "Checksum mismatch for $Wheel (expected $Expected, got $Actual)" }

# Verify SLSA build provenance attestations with GitHub CLI
gh attestation verify $Wheel --repo zsy1207/OpenLBM
gh attestation verify SHA256SUMS.txt --repo zsy1207/OpenLBM

# Install the verified binary wheel directly (no MSVC compiler required)
python -m pip install $Wheel
openlbm info -T 7 -L 5
```
