#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 1
fi

: "${SCCACHE_VERSION:?SCCACHE_VERSION must be set}"

expected_version="sccache ${SCCACHE_VERSION}"
actual_version=$(sccache --version | tr -d '\r')
if [ "${actual_version}" != "${expected_version}" ]; then
  echo "Expected ${expected_version}, got: ${actual_version}" >&2
  exit 1
fi

sccache --start-server || true
sccache --zero-stats
"$@"
stats=$(sccache --show-stats | tr -d '\r')
printf '%s\n' "${stats}"
cacheable=$(printf '%s\n' "${stats}" | awk '/^Cache (hits|misses)[[:space:]]+[0-9]+$/ { sum += $NF } END { print sum + 0 }')
echo "sccache cacheable calls: ${cacheable}"
test "${cacheable}" -gt 0
