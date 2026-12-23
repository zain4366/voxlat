"""Combustion gas from NASA CEA (NASA's own package ``cea``, Apache 2.0), in SI units (Task R1).

``Combustion(cfg)`` gives the performance (c*, T_c, Isp, C_f), the gas state at the
chamber, throat and exit stations with equilibrium **and** frozen transport
properties, and the equilibrium expansion path used by the 1D nozzle flow.

Values are ideal CEA results. The efficiencies of the config are applied only where a
name says ``delivered``. Until 2026-12-23 this module used RocketCEA (GPLv3); both agree within 0.1 % at the chamber and
the throat (results/rocket_cea_compare.json). ``cea`` is imported on first use:
``pip install -e ".[rocket]"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from voxlat.rocket.config import RocketConfig

__all__ = ["Combustion", "ExpansionPath", "GasState", "Performance", "Transport", "G0", "R_UNIVERSAL"]

G0 = 9.80665  # m/s^2
R_UNIVERSAL = 8.314462618  # J/(mol K)
STATIONS = ("chamber", "throat", "exit")


# K, normal boiling points: the state of the liquids in the CEA library
REACTANTS = {"CH4": ("CH4(L)", 111.643), "LOX": ("O2(L)", 90.17)}


class _Cea:
    """Shifting equilibrium expansion from an infinite-area chamber; pressures in Pa."""

    def __init__(self, oxidizer: str, fuel: str, mixture_ratio: float, chamber_pressure: float):
        try:
            import cea
        except ImportError as exc:  # pragma: no cover - depends on the installation
            raise ImportError('voxlat.rocket.combustion needs NASA\'s package cea: pip install -e ".[rocket]"') from exc
        names, temperature = zip(*(REACTANTS[k] for k in (fuel, oxidizer)), strict=True)
        reactants = cea.Mixture(list(names))
        self._cea, self._pc = cea, chamber_pressure / 1e5  # bar
        self._weights = reactants.of_ratio_to_weights(np.array([0.0, 1.0]), np.array([1.0, 0.0]), mixture_ratio)
        self._hc = reactants.calc_property(cea.ENTHALPY, self._weights, np.array(temperature)) / cea.R
        self._solver = cea.RocketSolver(cea.Mixture(list(names), products_from_reactants=True), reactants=reactants, transport=True)

    def stations(self, **where: list[float]) -> Any:
        """Chamber, throat and the stations of ``pi_p`` (p_c / p) or ``supar`` (A / A_t)."""
        s = self._cea.RocketSolution(self._solver)
        self._solver.solve(s, self._weights, self._pc, hc=self._hc, **where)
        if not s.converged:
            raise RuntimeError(f"CEA did not converge for {where}")
        return s


@dataclass(frozen=True)
class Transport:
    cp: float  # J/(kg K)
    viscosity: float  # Pa s
    conductivity: float  # W/(m K)
    prandtl: float


@dataclass(frozen=True)
class GasState:
    """Gas at one station. ``gamma`` is the equilibrium isentropic exponent of CEA."""

    pressure: float  # Pa
    temperature: float  # K
    density: float  # kg/m^3
    sound_speed: float  # m/s
    mach: float
    gamma: float
    molar_mass: float  # kg/mol
    equilibrium: Transport
    frozen: Transport


@dataclass(frozen=True)
class Performance:
    cstar: float  # m/s
    chamber_temperature: float  # K
    expansion_ratio: float
    isp_vacuum: float  # s
    isp_sea_level: float  # s
    cf_vacuum: float
    cf_sea_level: float
    isp_sea_level_delivered: float  # s, with both efficiencies
    cstar_delivered: float  # m/s


@dataclass(frozen=True)
class ExpansionPath:
    """Equilibrium isentrope sampled at CEA stations, ordered by falling pressure."""

    pressure: np.ndarray  # Pa
    temperature: np.ndarray  # K
    gamma: np.ndarray
    molar_mass: np.ndarray  # kg/mol


class Combustion:
    """CEA results for the engine of ``cfg``; ``mixture_ratio`` and ``chamber_pressure`` can be overridden."""

    def __init__(self, cfg: RocketConfig, *, mixture_ratio: float | None = None, chamber_pressure: float | None = None):
        self.cfg = cfg
        self.mixture_ratio = float(cfg.engine.mixture_ratio if mixture_ratio is None else mixture_ratio)
        self.chamber_pressure = float(cfg.engine.chamber_pressure if chamber_pressure is None else chamber_pressure)
        if self.chamber_pressure <= cfg.nozzle.exit_pressure or self.mixture_ratio <= 0:
            raise ValueError("chamber pressure must exceed the exit pressure and O/F must be positive")
        self._cea = _Cea(cfg.engine.oxidizer, cfg.engine.fuel, self.mixture_ratio, self.chamber_pressure)

    @cached_property
    def _design(self) -> Any:
        return self._cea.stations(pi_p=[self.chamber_pressure / self.cfg.nozzle.exit_pressure])

    @cached_property
    def expansion_ratio(self) -> float:
        """A_e / A_t that expands to ``cfg.nozzle.exit_pressure``."""
        return float(self._design.ae_at[2])

    @cached_property
    def performance(self) -> Performance:
        s, e = self._design, self.cfg.engine
        cstar = float(np.ravel(s.c_star)[-1])
        isp_vac = float(s.Isp_vacuum[2]) / G0
        isp_sl = isp_vac - e.ambient_pressure * self.expansion_ratio * cstar / self.chamber_pressure / G0
        return Performance(
            cstar=cstar, chamber_temperature=float(s.T[0]),
            expansion_ratio=self.expansion_ratio, isp_vacuum=isp_vac, isp_sea_level=isp_sl,
            cf_vacuum=isp_vac * G0 / cstar, cf_sea_level=isp_sl * G0 / cstar,
            isp_sea_level_delivered=isp_sl * e.cstar_efficiency * e.nozzle_efficiency,
            cstar_delivered=cstar * e.cstar_efficiency,
        )

    def state(self, station: str) -> GasState:
        """Gas at ``"chamber"``, ``"throat"`` or ``"exit"`` (shifting equilibrium expansion)."""
        if station not in STATIONS:
            raise ValueError(f"station must be one of {STATIONS}, got {station!r}")
        s, i = self._design, STATIONS.index(station)
        mu = float(s.viscosity[i]) * 1e-4  # millipoise
        transport = [Transport(float(cp[i]) * 1e3, mu, float(k[i]) * 0.1, float(pr[i]))  # kJ/(kg K), mW/(cm K)
                     for cp, k, pr in ((s.cp_eq, s.conductivity_eq, s.Pr_eq), (s.cp_fr, s.conductivity_fr, s.Pr_fr))]
        return GasState(
            pressure=float(s.P[i]) * 1e5, temperature=float(s.T[i]), density=float(s.density[i]), sound_speed=float(s.sonic_velocity[i]),
            mach=float(s.Mach[i]), gamma=float(s.gamma_s[i]), molar_mass=float(s.MW[i]) * 1e-3,
            equilibrium=transport[0], frozen=transport[1],
        )

    @cached_property
    def expansion_path(self) -> ExpansionPath:
        """Chamber, throat and supersonic stations out to 1.3 times the design area ratio."""
        s = self._cea.stations(supar=[float(v) for v in np.geomspace(1.05, 1.3 * self.expansion_ratio, 10)])
        return ExpansionPath(np.array(s.P) * 1e5, np.array(s.T), np.array(s.gamma_s), np.array(s.MW) * 1e-3)
