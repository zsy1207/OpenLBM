"""The historical all-field mean-free steady subspace is not the full dry model.

This synthetic test protects the distinction between a constrained equation
and postprocessing a full physical solution. It does not implement or claim
parity with the old time-discrete AIM algorithm.
"""

from __future__ import annotations

import numpy as np
from openlbm import DryLBM


def test_non_zonal_projected_equation_is_not_full_solve_then_truncate() -> None:
    with DryLBM(
        truncation=3,
        nlev=2,
        vertical_scheme="ARAKAWA_SUAREZ",
        hdiff_order=2,
        hdiff_efold_sec=43200.0,
        hdiff_momentum_mode="historical_shifted",
        pi_damping=0.0,
        num_threads=1,
    ) as model:
        shape = (model.nlev, model.nlat, model.nlon)
        lat = np.deg2rad(model.lat)[None, :, None]
        lon = np.deg2rad(model.lon)[None, None, :]
        sigma = model.sigma[:, None, None]
        c, s = np.cos(lat), np.sin(lat)
        model.set_basic_state(
            u=np.broadcast_to((8.0 + 3.0 * sigma) * c + 3.0 * c * np.cos(lon), shape).copy(),
            v=np.broadcast_to(2.0 * c * np.sin(lon), shape).copy(),
            T=np.broadcast_to(220.0 + 55.0 * sigma + 6.0 * s + 4.0 * c * np.cos(lon), shape).copy(),
            ps=1.0e5 + 1000.0 * s[0] + 800.0 * (c * np.cos(lon))[0],
            spectral_truncate=False,
            warn_subtruncation=False,
        )
        # Each field/level row has a degree-zero coefficient at index 0.
        # The historical dry steady packed representation excludes it for
        # every field, including temperature (which is *not* a modern gauge).
        keep = np.arange(model.state_size) % model.nmodes != 0
        indices = np.flatnonzero(keep)
        scale = np.repeat([1e-6] * 4 + [1.0] * 2 + [1e-3], model.nmodes)
        x = np.zeros(model.state_size)
        x[keep] = scale[keep] * np.random.default_rng(915).normal(size=len(indices))

        # Manufacturable full tendency, then explicit projection of the
        # historical forcing. This isolates algebra, not an independent
        # validation of the physical equations.
        f = -model.apply_operator(x)
        f[~keep] = 0.0
        rhs = f[keep] / scale[keep]
        den = np.linalg.norm(rhs)

        # Independent tiny dense scaled representation of P(-L)P.
        matrix = np.empty((len(indices), len(indices)))
        for j, i in enumerate(indices):
            basis = np.zeros(model.state_size)
            basis[i] = scale[i]
            matrix[:, j] = -model.apply_operator(basis)[keep] / scale[keep]
        y = np.linalg.solve(matrix, rhs)
        expected = np.zeros_like(x)
        expected[keep] = y * scale[keep]
        np.testing.assert_allclose(expected / scale, x / scale, rtol=1e-9, atol=1e-9)

        # A valid projected steady state may have nonzero omitted physical
        # tendencies. Never relabel the retained residual as full residual.
        projected_r = (model.apply_operator(expected) + f) / scale
        assert np.linalg.norm(projected_r[keep]) / den < 1e-12
        assert np.linalg.norm(projected_r) / den > 1e-4

        # Solving the ordinary full modern equations and only then discarding
        # means is a different operation, even when the pinned solve succeeds.
        modern, info = model.solve_steady_spec(f, tol=1e-11, max_iter=200, restart=50)
        assert info.pinned_converged
        # Independently check the complete physical residual except the one
        # uniform surface-pressure gauge equation, before changing the solution.
        check = np.ones(model.state_size, dtype=bool)
        check[-model.nmodes] = False
        full_r = (model.apply_operator(modern) + f) / scale
        assert np.linalg.norm(full_r[check]) / den < 1e-8
        modern[~keep] = 0.0
        post_r = (model.apply_operator(modern) + f) / scale
        assert np.linalg.norm(post_r[keep]) / den > 1e-5
        assert np.linalg.norm((modern - expected) / scale) / np.linalg.norm(expected / scale) > 1e-3
