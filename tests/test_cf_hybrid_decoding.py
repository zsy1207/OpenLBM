"""CF hybrid pressure metadata must survive xarray's full coordinate decoding."""

from pathlib import Path

import pytest
import xarray as xr
from openlbm import prepare_basic_state, reanalysis


@pytest.mark.parametrize("use_a_p0", [False, True])
@pytest.mark.parametrize("case", ["standard", "renamed", "distractor", "mslp"])
def test_hybrid_decode_coords_all(tmp_path: Path, use_a_p0: bool, case: str) -> None:
    src = reanalysis.make_synthetic_hybrid_dataset(n_lat=9, n_lon=16, use_a_p0=use_a_p0)
    expected = prepare_basic_state(src, truncation=7, nlev=5)
    keys = ("a", "b", "p0", "ps") if use_a_p0 else ("ap", "b", "ps")
    names = {key: key for key in keys}
    if case == "renamed":
        names = {key: f"declared_{key}" for key in keys}
        src = src.rename(names)
        # Exercise CF-only hybrid detection, with no standard name or alias fallback.
        src.lev.attrs.pop("standard_name")
    elif case == "distractor":
        src = src.rename({"ps": "ps_hyb"})
        names["ps"] = "ps_hyb"
        src["ps"] = (src.ps_hyb * 0.85).assign_attrs(src.ps_hyb.attrs)
    elif case == "mslp":
        names["ps"] = "msl"
        src["msl"] = src.ps.assign_attrs(standard_name="air_pressure_at_mean_sea_level")
    src.lev.attrs["formula_terms"] = " ".join(f"{key}: {name}" for key, name in names.items())
    path = tmp_path / "hybrid.nc"
    src.to_netcdf(path, engine="netcdf4")
    for mode in ("coordinates", "all"):
        with xr.open_dataset(path, engine="netcdf4", decode_coords=mode) as ds:
            if case == "mslp":
                with pytest.raises(ValueError, match="mean sea-level pressure"):
                    prepare_basic_state(ds, truncation=7, nlev=5)
                continue
            actual = prepare_basic_state(ds, truncation=7, nlev=5)
            xr.testing.assert_identical(actual, expected)
            if case == "distractor":
                with pytest.raises(ValueError, match="conflicts with CF"):
                    prepare_basic_state(ds, truncation=7, nlev=5, ps_var="ps")


def test_hybrid_formula_terms_duplicate_metadata() -> None:
    src = reanalysis.make_synthetic_hybrid_dataset(n_lat=9, n_lon=16)
    expected = prepare_basic_state(src, truncation=7, nlev=5)
    src.lev.encoding["formula_terms"] = "ps: ps b: b ap: ap"
    xr.testing.assert_identical(prepare_basic_state(src, truncation=7, nlev=5), expected)
    src.lev.encoding["formula_terms"] = "ps: different b: b ap: ap"
    with pytest.raises(ValueError, match="Conflicting hybrid formula_terms"):
        prepare_basic_state(src, truncation=7, nlev=5)
