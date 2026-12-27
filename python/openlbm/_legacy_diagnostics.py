"""Dry historical pressure velocity, height, and horizontal potentials.

These diagnostics reproduce the historical observation convention, not the
modern thermodynamic compression matrix. They never advance the model.
"""

from __future__ import annotations

import numpy as np

from .legacy_history import _copy_f64, _readonly


class _LegacyDryDiagnostics:
    """Fixed-background diagnostic coefficients in the user's sigma order."""

    def __init__(self, model, geometry, lap, gravity):
        self._model = model
        self._shape = (model.nlev, model.nlat, model.nlon)
        self._spec_shape = (model.nlev, model.nmodes)
        self._lap = _copy_f64(lap, "diagnostic Laplacian", (model.nmodes,))
        if self._lap[0] != 0 or np.any(self._lap[1:] >= 0):
            raise ValueError("invalid diagnostic spectral Laplacian")
        self._inv_lap = np.zeros_like(self._lap)
        self._inv_lap[1:] = 1 / self._lap[1:]
        self._zero = _readonly(np.zeros(self._spec_shape))
        self._sigma = _copy_f64(geometry["sigma"], "diagnostic sigma", (model.nlev,))
        half = _copy_f64(geometry["sigma_half"], "diagnostic sigma half", (model.nlev + 1,))
        thick = _copy_f64(geometry["dsigma"], "diagnostic thickness", (model.nlev,))
        self._bottom = slice(None) if half[0] > half[-1] else slice(None, None, -1)
        if half[0] < half[-1]:
            half = half[::-1]
        self._s = self._sigma[self._bottom, None, None]
        self._ds = thick[self._bottom, None, None]
        self._part = self._s - half[1:, None, None]
        self._height = _copy_f64(
            geometry["hydro_G"] / gravity, "diagnostic height matrix", (model.nlev, model.nlev)
        )
        basic = model.get_basic_state()
        self._u0 = _copy_f64(basic["u"], "diagnostic background u", self._shape)
        self._v0 = _copy_f64(basic["v"], "diagnostic background v", self._shape)
        self.base_pressure = _readonly(
            _copy_f64(basic["ps"], "diagnostic background pressure", self._shape[1:])
        )
        if np.any(self.base_pressure <= 0):
            raise ValueError("diagnostic background pressure must be positive")
        self._px, self._py = self._gradient(np.log(self.base_pressure))
        _, d0 = model.uv_to_vordiv(self._u0, self._v0)
        d0 = _copy_f64(d0, "diagnostic background divergence spectrum", self._spec_shape)
        dg = _copy_f64(model.spec_to_grid_3d(d0), "diagnostic background divergence", self._shape)
        self._base_coefficient = self._coefficient(dg, self._u0 * self._px + self._v0 * self._py)

    def _gradient(self, grid):
        # The scalar gradient equals the velocity synthesized from zero
        # vorticity and its Laplacian. Only the first level is needed.
        model = self._model
        scalar = _copy_f64(
            model.grid_to_spec_2d(grid), "diagnostic log-pressure spectrum", (model.nmodes,)
        )
        div = np.zeros(self._spec_shape)
        div[0] = scalar * self._lap
        u, v = model.vordiv_to_uv(self._zero, div)
        return (
            _copy_f64(u, "diagnostic gradient x", self._shape)[0].copy(),
            _copy_f64(v, "diagnostic gradient y", self._shape)[0].copy(),
        )

    def _coefficient(self, divergence, advection):
        # The old full-level pressure-velocity diagnostic integrates mass
        # from the top interface to the actual full level. Its partial
        # thickness is sigma-full minus sigma-upper, NOT the thermodynamic
        # AS adjoint omega_W coefficient.
        mass = (divergence + advection)[self._bottom]
        above = np.zeros_like(mass)
        above[:-1] = np.cumsum((mass * self._ds)[::-1], axis=0)[::-1][1:]
        return (self._s * advection[self._bottom] - above - self._part * mass)[self._bottom]

    def daily(self, current, previous_wind, log_pressure, pressure, u, v, temperature):
        """Evaluate linear averages with distinct mean log and physical pressure."""
        k = self._shape[0]
        model = self._model
        px, py = self._gradient(log_pressure)
        d = _copy_f64(
            model.spec_to_grid_3d(current[k : 2 * k]), "diagnostic divergence", self._shape
        )
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            adv = u * self._px + self._u0 * px + v * self._py + self._v0 * py
            w = self.base_pressure * self._coefficient(d, adv) + pressure * self._base_coefficient
            z = np.einsum("kl,lyx->kyx", self._height, temperature)
            # Old historical UV->vorticity/divergence emits both the
            # current and retained previous time levels per nominal tick.
            # The history accumulator weights them equally; n=0 is pinned.
            potentials = (current[: 2 * k] * 0.5 + previous_wind * 0.5) * self._inv_lap
            psi = _readonly(
                _copy_f64(model.spec_to_grid_3d(potentials[:k]), "daily psi", self._shape)
            )
            chi = _readonly(
                _copy_f64(model.spec_to_grid_3d(potentials[k:]), "daily chi", self._shape)
            )
        return (
            psi,
            chi,
            _readonly(_copy_f64(w, "daily W [Pa/s]", self._shape)),
            _readonly(_copy_f64(z, "daily Z [m]", self._shape)),
        )
