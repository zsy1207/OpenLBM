"""Full, small, nonzero model/default I/O smoke of an exact installed wheel."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import eccodes
import netCDF4
import numpy as np
import openlbm
import xarray
from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_linux_runtime(wheel, library, package):
    with zipfile.ZipFile(wheel) as archive:
        names = [
            n for n in archive.namelist() if n.startswith("openlbm.libs/libgomp-") and ".so.1" in n
        ]
        require(len(names) == 1, "missing exact bundled GNU OpenMP runtime")
        runtime = (package.parent / names[0]).resolve()
        require(
            runtime.is_file() and sha(runtime.read_bytes()) == sha(archive.read(names[0])),
            "installed GNU runtime SHA-256 mismatch",
        )
    maps = Path("/proc/self/maps").read_text().splitlines()
    mapped = {
        Path(parts[-1]).resolve()
        for line in maps
        if len(parts := line.split(maxsplit=5)) == 6 and parts[-1].startswith("/")
    }
    require(
        library in mapped and runtime in mapped,
        "actual Linux process did not map the exact wheel's native core/OpenMP runtime",
    )
    omp = {p for p in mapped if p.name.startswith(("libgomp", "libomp", "libiomp", "vcomp"))}
    require(
        omp == {runtime}, f"unexpected additional OpenMP runtime in this clean wheel test: {omp}"
    )
    print("Actual Linux loaded GNU OpenMP wheel runtime:", runtime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--expected-version")
    a = parser.parse_args()
    prefix = Path(sys.prefix).resolve()
    package = Path(openlbm.__file__).resolve().parent
    require(package.is_relative_to(prefix), "OpenLBM imported outside exact installed test prefix")
    version = importlib.metadata.version("openlbm")
    require(version == openlbm.__version__, "installed package version mismatch")
    if a.expected_version:
        require(version == a.expected_version, "unexpected release version")
    member = "openlbm/openlbm.dll" if sys.platform == "win32" else "openlbm/libopenlbm.so"
    expected_library = (package / Path(member).name).resolve()
    require(
        openlbm.find_library().resolve() == expected_library,
        "installed library lookup escaped package",
    )
    with zipfile.ZipFile(a.wheel) as archive:
        require(
            sha(expected_library.read_bytes()) == sha(archive.read(member)),
            "exact installed native bytes differ from wheel",
        )
    with (
        tempfile.TemporaryDirectory(prefix="openlbm-installed-io-") as tmp,
        DryLBM(truncation=7, nlev=5, num_threads=2) as model,
    ):
        require(
            Path(model._core.path).resolve() == expected_library and model.version == version,
            "loaded model identity mismatch",
        )
        require(
            model.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
            and model.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED,
            "unexpected default physics modes",
        )
        tmp_path = Path(tmp)
        dlon = (model.lon - 120.0 + 180.0) % 360.0 - 180.0
        horizontal = np.exp(
            -0.5 * (model.lat[:, None] / 10.0) ** 2 - 0.5 * (dlon[None, :] / 25.0) ** 2
        )
        forcing = (
            (2.0 / 86400.0) * np.sin(np.pi * model.sigma)[:, None, None] * horizontal[None, :, :]
        )
        result = model.solve_steady(forcing_T=forcing, tol=1e-8, max_iter=300, restart=40)
        info = result["info"]
        require(
            info.converged and info.rel_residual < 1e-8 and np.linalg.norm(result["T"]) > 0,
            f"nonzero steady solve failed: {info}",
        )
        require(
            all(np.isfinite(result[k]).all() for k in ("u", "v", "T", "ps", "vor", "div")),
            "non-finite steady result",
        )
        print("Nonzero steady solve", info.rel_residual, "T norm", np.linalg.norm(result["T"]))
        print(
            "Default dependencies",
            np.__version__,
            netCDF4.__version__,
            xarray.__version__,
            eccodes.codes_get_api_version(),
        )
        x = np.random.default_rng(20261225).standard_normal(model.state_size)
        for block in range(3 * model.nlev + 1):
            x[block * model.nmodes] = 0.0
        ref = model.apply_operator(x)
        require(np.linalg.norm(ref) > 0, "degenerate reference operator input")

        def compare(reopened, tol):
            require(
                reopened.vertical_scheme == model.vertical_scheme
                and reopened.hdiff_momentum_mode == model.hdiff_momentum_mode,
                "roundtrip changed model physics",
            )
            np.testing.assert_allclose(reopened.sigma_half, model.sigma_half, atol=1e-15, rtol=0.0)
            error = np.linalg.norm(reopened.apply_operator(x) - ref) / np.linalg.norm(ref)
            require(error < tol, f"operator roundtrip error {error} >= {tol}")
            print("Operator roundtrip relative L2", error)

        nc = tmp_path / "basic_state.nc"
        grib = tmp_path / "basic_state.grib2"
        model.to_netcdf(nc)
        with DryLBM.from_netcdf(nc) as reopened:
            compare(reopened, 1e-12)
        with DryLBM.from_xarray(model.to_xarray()) as reopened:
            compare(reopened, 1e-12)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.to_grib(grib)
        require(
            any("GRIB2 output does not store" in str(w.message) for w in caught),
            "missing GRIB2 configuration warning",
        )
        with DryLBM.from_grib(
            grib,
            truncation=model.truncation,
            sigma_half=model.sigma_half,
            vertical_scheme=model.vertical_scheme,
            hdiff_momentum_mode=model.hdiff_momentum_mode,
        ) as reopened:
            compare(reopened, 1e-5)
        if sys.platform.startswith("linux"):
            check_linux_runtime(a.wheel, expected_library, package)
    print("Exact installed wheel full I/O smoke passed", version)


if __name__ == "__main__":
    main()
