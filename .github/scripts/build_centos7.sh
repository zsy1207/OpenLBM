#!/usr/bin/env bash
# Build a local x86-64 wheel and a relocatable Python runtime for glibc 2.17.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
scripts="$repo/.github/scripts"
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "Build the CentOS 7 package on an x86-64 Linux host." >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/artifacts"
prefix="$work/runtime"
python="$prefix/bin/python"
archive=openlbm-centos7-x86_64.tar.gz

# Download the locked Python, ecCodes and build tools on the modern host.
# Neither the compiler container nor the legacy OS needs network access.
(
    cd "$work"
    curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 -o micromamba.tar.bz2 \
        https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2
    echo "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad  micromamba.tar.bz2" | sha256sum -c -
    tar -xjf micromamba.tar.bz2 bin/micromamba
    export HOME="$work" MAMBA_ROOT_PREFIX="$work/mamba" XDG_CACHE_HOME="$work/cache"
    bin/micromamba create --no-rc --yes -p "$prefix" -f "$scripts/centos7/runtime-linux-64.lock"
    "$python" -I -m pip download --only-binary=:all: --require-hashes --dest tools \
        -r "$scripts/centos7/build-requirements.txt"
)

builder=$(cd "$scripts" && "$python" -B -c 'from repair_manylinux_wheel import CENTOS7_IMAGE; print(CENTOS7_IMAGE)')
centos=docker.io/library/centos@sha256:be65f488b7764ad3638f236b7b515b3678369a5124c47b8d32916d6487418ea4
run=(docker run --rm -i --network none --user "$(id -u):$(id -g)"
     -e HOME=/tmp -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1)
"${run[@]}" -v "$repo:/src:ro" -v "$work/tools:/tools:ro" -v "$work/artifacts:/out" \
    "$builder" bash -seu <<'BUILD'
test "$(getconf GNU_LIBC_VERSION)" = "glibc 2.17"
cd /src
export CMAKE_BUILD_PARALLEL_LEVEL=3
cmake -S . -B /tmp/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DOPENLBM_WERROR=ON
cmake --build /tmp/native --config Release
ctest --test-dir /tmp/native -C Release --output-on-failure --no-tests=error

/opt/python/cp312-cp312/bin/python -m venv /tmp/build-env
export PATH="/tmp/build-env/bin:$PATH" PIP_NO_INDEX=1
python -m pip install --require-hashes --find-links=/tools -r .github/scripts/centos7/build-requirements.txt
python -m pip wheel --no-deps --no-build-isolation -Cbuild-dir=/tmp/skbuild -w /tmp/raw .
python .github/scripts/repair_manylinux_wheel.py --centos7 --wheel /tmp/raw/openlbm-*.whl --dest-dir /out
BUILD

"$python" -I -m pip install --no-index "$work"/artifacts/openlbm-*.whl
"$prefix/bin/conda-pack" -p "$prefix" -j 2 --compress-level 3 -o "$work/artifacts/$archive"
version=$("$python" -I -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["version"])' "$repo/pyproject.toml")

# Only the finished artifacts and verification scripts are visible to CentOS.
"${run[@]}" -v "$scripts:/checks:ro" -v "$work/artifacts:/out:ro" \
    -e ARCHIVE="$archive" -e VERSION="$version" "$centos" bash -seu <<'TEST'
cat /etc/centos-release
test "$(getconf GNU_LIBC_VERSION)" = "glibc 2.17"
cd /tmp
dest=$(mktemp -d)
tar -xzf "/out/$ARCHIVE" -C "$dest"
export PATH="$dest/bin:$PATH" PYTHONNOUSERSITE=1
python "$dest/bin/conda-unpack"
python -m pip check
grib_ls -V
openlbm info -T 7 -L 5
args=(--wheel /out/openlbm-*.whl --expected-version "$VERSION")
python -I /checks/verify_installed_wheel_io.py "${args[@]}"
OPENLBM_SIMD=sse2 python -I /checks/verify_installed_wheel_io.py "${args[@]}"
python -I /checks/verify_installed_wheel_aim.py --mode aim "${args[@]}"
TEST

mkdir -p "$repo/dist"
out=$(mktemp -d "$repo/dist/centos7.XXXXXXXX")
cd "$work/artifacts"
sha256sum "$archive" openlbm-*.whl > SHA256SUMS
cp "$archive" openlbm-*.whl SHA256SUMS "$out/"
(cd "$out" && sha256sum -c SHA256SUMS)
echo "Verified local CentOS 7 artifacts in $out"
