#!/usr/bin/env bash
# Build a separate PyPI wheel for older glibc without changing the modern wheel.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
out=${1:?Usage: build_manylinux2014.sh OUTPUT_DIRECTORY}
out=$(realpath -m "$out")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/raw" "$work/final" "$work/python" "$work/deps"
cd "$repo"
version=$(python -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
builder=$(cd .github/scripts && python -B -c 'from repair_manylinux_wheel import CENTOS7_IMAGE; print(CENTOS7_IMAGE)')
repair=$(cd .github/scripts && python -B -c 'from repair_manylinux_wheel import IMAGE_X86_64; print(IMAGE_X86_64)')
centos=docker.io/library/centos@sha256:be65f488b7764ad3638f236b7b515b3678369a5124c47b8d32916d6487418ea4
run=(docker run --rm -i --network none --user "$(id -u):$(id -g)" -e HOME=/tmp)
python -m pip download --only-binary=:all: --require-hashes --dest "$work/tools" \
    -r .github/scripts/centos7/build-requirements.txt

"${run[@]}" -v "$repo:/src:ro" -v "$work/tools:/tools:ro" -v "$work/raw:/raw" \
    -v "$work/python:/interpreters" "$builder" bash -seu <<'BUILD'
test "$(getconf GNU_LIBC_VERSION)" = "glibc 2.17"
cd /src
# Copy only the interpreters and their private runtime dependencies for testing.
# The test image supplies its own system glibc and libstdc++.
for py in cp310 cp311 cp312; do
    cp -a "$(readlink -f "/opt/python/$py-$py")" "/interpreters/$py"
done
mkdir /interpreters/dso
cp -L /usr/local/lib/libcrypt.so.2 /opt/_internal/openssl-3.5/lib/lib{crypto,ssl}.so.3 \
    /opt/_internal/sqlite3/lib/libsqlite3.so /interpreters/dso/
/opt/python/cp312-cp312/bin/python -m venv /tmp/build-env
export PATH="/tmp/build-env/bin:$PATH" PIP_NO_INDEX=1 CMAKE_BUILD_PARALLEL_LEVEL=3
python -m pip install --require-hashes --find-links=/tools -r .github/scripts/centos7/build-requirements.txt
OPENLBM_MANYLINUX2014=1 python -m pip wheel -v --no-deps --no-build-isolation \
    -Cbuild-dir=/tmp/skbuild -Cbuild.verbose=true -w /raw .
BUILD

# Use the same pinned, source-verified GNU runtime for both public Linux wheels.
"${run[@]}" -v "$repo/.github/scripts:/checks:ro" -v "$work/raw:/raw:ro" \
    -v "$work/final:/out" "$repair" bash -seu <<'REPAIR'
/opt/python/cp312-cp312/bin/python /checks/repair_manylinux_wheel.py \
    --manylinux2014 --wheel /raw/openlbm-*.whl --dest-dir /out
REPAIR

wheel="openlbm-$version-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
# Resolve the exact wheel's complete dependency graph on the networked host.
# No constraints file, preinstalled Python packages or compiler on the target.
for py in 310 311 312; do
    python -m pip download --only-binary=:all: --implementation cp --python-version "$py" \
        --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
        --platform manylinux_2_12_x86_64 --platform manylinux2010_x86_64 \
        --platform manylinux1_x86_64 --dest "$work/deps" "$work/final/${wheel}[aim]"
done

"${run[@]}" -v "$repo/.github/scripts:/checks:ro" -v "$work/python:/python:ro" \
    -v "$work/deps:/wheels:ro" -e VERSION="$version" -e WHEEL="$wheel" \
    -e LD_LIBRARY_PATH=/python/dso -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
    "$centos" bash -seu <<'TEST'
cat /etc/centos-release
test "$(getconf GNU_LIBC_VERSION)" = "glibc 2.17"
cd /tmp
export PIP_NO_INDEX=1 PIP_FIND_LINKS=/wheels PIP_ONLY_BINARY=:all: PYTHONNOUSERSITE=1
for py in cp310 cp311 cp312; do
    "/python/$py/bin/python" -m venv "/tmp/$py"
    (
        export PATH="/tmp/$py/bin:$PATH"
        python -V
        python -m pip install "openlbm==$VERSION"
        python -m pip check
        python -m eccodes selfcheck
        openlbm info -T 7 -L 5
        args=(--wheel "/wheels/$WHEEL" --expected-version "$VERSION")
        python -I /checks/verify_installed_wheel_io.py "${args[@]}"
        OPENLBM_SIMD=sse2 python -I /checks/verify_installed_wheel_io.py "${args[@]}"
        python -I /checks/verify_installed_wheel_aim.py --mode default "${args[@]}"
        python -m pip install "openlbm[aim]==$VERSION"
        python -m pip check
        python -I /checks/verify_installed_wheel_aim.py --mode aim "${args[@]}"
    )
done
TEST
cmp "$work/deps/$wheel" "$work/final/$wheel"
mkdir -p "$out"
cp "$work/final/$wheel" "$out/"
sha256sum "$out/$wheel"
