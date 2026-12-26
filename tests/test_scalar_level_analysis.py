"""Scalar analysis must not mix independent levels, including partial batches."""

import numpy as np
import pytest
from openlbm import DryLBM


@pytest.mark.parametrize(("nlat", "nlon"), [(32, 64), (34, 64), (136, 64)])
def test_scalar_analysis_preserves_each_level_scale(nlat: int, nlon: int) -> None:
    # Exercise complete packed rows, a non-multiple-of-four half-latitude count,
    # and a legal latitude count larger than the longitude scratch capacity.
    with DryLBM(truncation=15, nlev=11, nlat=nlat, nlon=nlon, num_threads=1) as model:
        rng = np.random.default_rng(7421)
        grid = rng.standard_normal((model.nlev, nlat, nlon))
        # Distinct level order, zero lanes, opposite signs and a huge scale
        # disparity make an accidental cross-lane read observable in the weak lanes.
        scales = np.array([2**40, 0, -1, 2.0**-40, 1, -(2**40), 0, -3, 2, 0, 0.25])
        grid *= scales[:, None, None]
        spec = model.grid_to_spec_3d(grid)
        for level, scale in enumerate(scales):
            if scale == 0:
                assert np.count_nonzero(spec[level]) == 0
            else:
                reference = model.grid_to_spec_2d(grid[level])
                assert np.max(np.abs(spec[level] - reference)) <= 1e-13 * np.max(np.abs(reference))
        np.testing.assert_array_equal(spec, model.grid_to_spec_3d(grid))
