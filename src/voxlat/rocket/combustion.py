"""Combustion gas from NASA CEA (through ``rocketcea``), in SI units (Task R1).

``Combustion(cfg)`` gives the performance (c*, T_c, Isp, C_f), the gas state at the
chamber, throat and exit stations with equilibrium **and** frozen transport
properties, and the equilibrium expansion path used by the 1D nozzle flow.

Values are ideal CEA results. The efficiencies of the config are applied only where a
name says ``delivered``. ``rocketcea`` is imported on first use:
``pip install -e ".[rocket]"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

import numpy as np

from voxlat.rocket.config import RocketConfig

__all__ = ["Combustion", "ExpansionPath", "GasState", "Performance", "Transport", "G0", "R_UNIVERSAL"]

G0 = 9.80665  # m/s^2
R_UNIVERSAL = 8.314462618  # J/(mol K)
STATIONS = ("chamber", "throat", "exit")


@lru_cache(maxsize=8)
def _cea(oxidizer: str, fuel: str) -> Any:
    try:
        from rocketcea.cea_obj_w_units import CEA_Obj
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise ImportError('voxlat.rocket.combustion needs rocketcea: pip install -e ".[rocket]"') from exc
    return CEA_Obj(
        oxName=oxidizer, fuelName=fuel, pressure_units="bar", cstar_units="m/s", temperature_units="K",
        isp_units="sec", specific_heat_units="J/kg-K", viscosity_units="millipoise",
        thermal_cond_units="W/cm-degC", sonic_velocity_units="m/s", density_units="kg/m^3",
    )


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
    isp_sea_level_frozen: float  # s, composition frozen from the throat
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
        self._c = _cea(cfg.engine.oxidizer, cfg.engine.fuel)
        self._pc = self.chamber_pressure / 1e5  # bar

    @cached_property
    def expansion_ratio(self) -> float:
        """A_e / A_t that expands to ``cfg.nozzle.exit_pressure``."""
        return float(self._c.get_eps_at_PcOvPe(
            Pc=self._pc, MR=self.mixture_ratio, PcOvPe=self.chamber_pressure / self.cfg.nozzle.exit_pressure))

    @cached_property
    def performance(self) -> Performance:
        c, a, e = self._c, dict(Pc=self._pc, MR=self.mixture_ratio, eps=self.expansion_ratio), self.cfg.engine
        pa = e.ambient_pressure / 1e5
        cstar = float(c.get_Cstar(Pc=self._pc, MR=self.mixture_ratio))
        isp_vac = float(c.get_Isp(**a))
        isp_sl = float(c.estimate_Ambient_Isp(**a, Pamb=pa)[0])
        isp_fr = float(c.estimate_Ambient_Isp(**a, Pamb=pa, frozen=1, frozenAtThroat=1)[0])
        return Performance(
            cstar=cstar, chamber_temperature=float(c.get_Tcomb(Pc=self._pc, MR=self.mixture_ratio)),
            expansion_ratio=self.expansion_ratio, isp_vacuum=isp_vac, isp_sea_level=isp_sl,
            cf_vacuum=isp_vac * G0 / cstar, cf_sea_level=isp_sl * G0 / cstar, isp_sea_level_frozen=isp_fr,
            isp_sea_level_delivered=isp_sl * e.cstar_efficiency * e.nozzle_efficiency,
            cstar_delivered=cstar * e.cstar_efficiency,
        )

    def _transport(self, station: str, frozen: int) -> Transport:
        f = {"chamber": self._c.get_Chamber_Transport, "throat": self._c.get_Throat_Transport,
             "exit": self._c.get_Exit_Transport}[station]
        cp, mu, k, pr = f(Pc=self._pc, MR=self.mixture_ratio, eps=self.expansion_ratio, frozen=frozen)
        return Transport(float(cp), float(mu) * 1e-4, float(k) * 100.0, float(pr))  # millipoise, W/(cm K)

    def state(self, station: str) -> GasState:
        """Gas at ``"chamber"``, ``"throat"`` or ``"exit"`` (shifting equilibrium expansion)."""
        if station not in STATIONS:
            raise ValueError(f"station must be one of {STATIONS}, got {station!r}")
        c, a, i = self._c, dict(Pc=self._pc, MR=self.mixture_ratio, eps=self.expansion_ratio), STATIONS.index(station)
        mw, gam = (c.get_Chamber_MolWt_gamma, c.get_Throat_MolWt_gamma, c.get_exit_MolWt_gamma)[i](**a)
        ratio = (1.0, c.get_Throat_PcOvPe(Pc=self._pc, MR=self.mixture_ratio), c.get_PcOvPe(**a))[i]
        return GasState(
            pressure=self.chamber_pressure / float(ratio),
            temperature=float(c.get_Temperatures(**a)[i]),
            density=float(c.get_Densities(**a)[i]),
            sound_speed=float(c.get_SonicVelocities(**a)[i]),
            mach=(0.0, 1.0, float(c.get_MachNumber(**a)))[i],
            gamma=float(gam), molar_mass=float(mw) * 1e-3,
            equilibrium=self._transport(station, 0), frozen=self._transport(station, 1),
        )

    @cached_property
    def expansion_path(self) -> ExpansionPath:
        """Chamber, throat and supersonic stations out to 1.3 times the design area ratio."""
        c, pc, mr = self._c, self._pc, self.mixture_ratio
        rows = []
        for st in ("chamber", "throat"):
            s = self.state(st)
            rows.append((s.pressure, s.temperature, s.gamma, s.molar_mass))
        for eps in np.geomspace(1.05, 1.3 * self.expansion_ratio, 10):
            mw, gam = c.get_exit_MolWt_gamma(Pc=pc, MR=mr, eps=float(eps))
            rows.append((self.chamber_pressure / float(c.get_PcOvPe(Pc=pc, MR=mr, eps=float(eps))),
                         float(c.get_Temperatures(Pc=pc, MR=mr, eps=float(eps))[2]), float(gam), float(mw) * 1e-3))
        return ExpansionPath(*(np.array(col) for col in zip(*rows, strict=True)))
