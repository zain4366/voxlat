"""Real-fluid coolant properties from CoolProp as fast lookup tables (Task R3).

Two tables per fluid: against (enthalpy, pressure) for the bulk and against (temperature, pressure) for the wall.
Enthalpy is the natural variable near the pseudo-critical point, where c_p peaks but T(h) stays smooth.
Tables are built once (a few seconds) and kept in ``data/fields/`` (not in git).

CoolProp's methane equation of state is fitted up to 625 K; hotter wall states are its extrapolation.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

import numpy as np

from voxlat.utils.paths import data_dir

__all__ = ["RealFluid"]

_NAMES = ("temperature", "density", "viscosity", "conductivity", "cp", "enthalpy")
_TABLE_VERSION = 1


def _coolprop_state(fluid: str) -> Any:
    try:
        import CoolProp
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise ImportError('voxlat.rocket.fluid needs CoolProp: pip install -e ".[rocket]"') from exc
    return CoolProp, CoolProp.AbstractState("HEOS", fluid)


class RealFluid:
    """Supercritical coolant. ``bulk(h, p)`` and ``wall(T, p)`` return dicts of arrays in SI units."""

    def __init__(self, fluid: str = "Methane", *, temperature_range: tuple[float, float] = (100.0, 1200.0),
                 pressure_range: tuple[float, float] = (47e5, 135e5), n_pressure: int = 89, n: int = 900):
        self.fluid = fluid
        self.pressure_range = pressure_range
        self.temperature_range = temperature_range
        key = hashlib.sha1(repr((fluid, temperature_range, pressure_range, n_pressure, n, _TABLE_VERSION)).encode()).hexdigest()[:12]
        path = data_dir() / "fields" / f"rocket_fluid_{fluid.lower()}_{key}.npz"
        self.p = np.linspace(*pressure_range, n_pressure)
        # dense below 350 K (pseudo-critical region), coarse above
        self.T = np.concatenate([np.linspace(temperature_range[0], 350.0, 2 * n // 3, endpoint=False),
                                 np.linspace(350.0, temperature_range[1], n - 2 * n // 3)])
        if path.is_file():
            with np.load(path) as z:
                self.h, self._hp, self._tp = z["h"], z["hp"], z["tp"]
        else:
            self._build(n)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, h=self.h, hp=self._hp, tp=self._tp)

    def _build(self, n: int) -> None:
        cp_mod, st = _coolprop_state(self.fluid)

        def props() -> tuple[float, ...]:
            return st.T(), st.rhomass(), st.viscosity(), st.conductivity(), st.cpmass(), st.hmass()

        self._tp = np.empty((len(_NAMES), self.T.size, self.p.size))
        for j, p in enumerate(self.p):
            for i, t in enumerate(self.T):
                st.update(cp_mod.PT_INPUTS, p, t)
                self._tp[:, i, j] = props()
        # enthalpy range common to all pressures; T(h) at each pressure inverts the T table, then exact evaluation
        lo, hi = self._tp[5, 0].max(), self._tp[5, -1].min()
        mid = lo + 0.45 * (hi - lo)
        self.h = np.concatenate([np.linspace(lo, mid, 2 * n // 3, endpoint=False), np.linspace(mid, hi, n - 2 * n // 3)])
        self._hp = np.empty((len(_NAMES), self.h.size, self.p.size))
        for j, p in enumerate(self.p):
            guess = np.interp(self.h, self._tp[5, :, j], self.T)
            for i, h in enumerate(self.h):
                t = guess[i]
                for _ in range(20):  # Newton on h(T)
                    st.update(cp_mod.PT_INPUTS, p, t)
                    dt = (h - st.hmass()) / st.cpmass()
                    t += dt
                    if abs(dt) < 1e-7 * t:
                        break
                st.update(cp_mod.PT_INPUTS, p, t)
                self._hp[:, i, j] = props()

    def _lookup(self, table: np.ndarray, axis: np.ndarray, v: Any, p: Any, what: str) -> dict[str, np.ndarray]:
        v, p = np.broadcast_arrays(np.asarray(v, dtype=float), np.asarray(p, dtype=float))
        if np.any(p < self.p[0]) or np.any(p > self.p[-1]):
            raise ValueError(f"pressure outside the property table {self.pressure_range} Pa: {p.min():.4g}..{p.max():.4g}")
        if np.any(v < axis[0]) or np.any(v > axis[-1]):
            raise ValueError(f"{what} outside the property table: {v.min():.5g}..{v.max():.5g}")
        i = np.clip(np.searchsorted(axis, v, side="right") - 1, 0, axis.size - 2)
        fj = (p - self.p[0]) / (self.p[1] - self.p[0])
        j = np.clip(fj.astype(int), 0, self.p.size - 2)
        a, b = (v - axis[i]) / (axis[i + 1] - axis[i]), fj - j
        out = ((1 - a) * (1 - b) * table[:, i, j] + a * (1 - b) * table[:, i + 1, j]
               + (1 - a) * b * table[:, i, j + 1] + a * b * table[:, i + 1, j + 1])
        d = dict(zip(_NAMES, out, strict=True))
        d["prandtl"] = d["cp"] * d["viscosity"] / d["conductivity"]
        return d

    def bulk(self, enthalpy: Any, pressure: Any) -> dict[str, np.ndarray]:
        return self._lookup(self._hp, self.h, enthalpy, pressure, "enthalpy")

    def wall(self, temperature: Any, pressure: Any) -> dict[str, np.ndarray]:
        return self._lookup(self._tp, self.T, temperature, pressure, "temperature")

    def enthalpy(self, temperature: Any, pressure: Any) -> Any:
        return self.wall(temperature, pressure)["enthalpy"]

    def pseudocritical_temperature(self, pressure: Any) -> Any:
        """Temperature of the c_p maximum."""
        t_peak = self.T[np.argmax(self._tp[4], axis=0)]
        return np.interp(pressure, self.p, t_peak)


@lru_cache(maxsize=4)
def coolant(fluid: str = "Methane") -> RealFluid:
    """Shared instance with the default ranges."""
    return RealFluid(fluid)
