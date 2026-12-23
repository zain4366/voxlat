"""Gas-side heat transfer of the thrust chamber: Bartz correlation (Task R2).

    h_g = 0.026 / D_t^0.2 * (mu^0.2 c_p / Pr^0.6)_0 * (p_c / c*)^0.8 * (D_t / R_c)^0.1 * (A_t / A)^0.9 * sigma

D. R. Bartz, Jet Propulsion 27(1), 1957; layout as in NASA SP-125 (Huzel & Huang, 1971), Eqs. 4-13 and 4-14.
Transport properties are taken at the stagnation state from CEA. **Frozen** values are the default: the
equilibrium c_p contains the reaction enthalpy and gives a several times larger, unphysical h_g.

Everything here is a correlation for a smooth wall without combustion details near the injector. ``calibration``
scales h_g, so that its uncertainty can be carried through the later tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from voxlat.rocket.config import RocketConfig
from voxlat.rocket.nozzle import design_engine

__all__ = ["HotGas", "adiabatic_wall_temperature", "bartz_coefficient", "bartz_sigma"]

STEFAN_BOLTZMANN = 5.670374419e-8


def bartz_sigma(wall_temperature: Any, stagnation_temperature: float, mach: Any, gamma: Any, *, omega: float = 0.6) -> Any:
    """Property-variation factor for mu ~ T^omega (SP-125, Eq. 4-14 for omega = 0.6)."""
    f = 1.0 + (np.asarray(gamma) - 1.0) / 2.0 * np.asarray(mach) ** 2
    ratio = np.asarray(wall_temperature) / stagnation_temperature
    return 1.0 / ((0.5 * ratio * f + 0.5) ** (0.8 - omega / 5.0) * f ** (omega / 5.0))


def bartz_coefficient(
    *, throat_diameter: float, curvature_radius: float, chamber_pressure: float, cstar: float,
    cp: float, viscosity: float, prandtl: float, area_ratio: Any, sigma: Any = 1.0,
) -> Any:
    """h_g in W/(m^2 K); ``area_ratio`` is A / A_t, ``cstar`` the delivered value."""
    return (0.026 / throat_diameter**0.2 * viscosity**0.2 * cp / prandtl**0.6 * (chamber_pressure / cstar) ** 0.8
            * (throat_diameter / curvature_radius) ** 0.1 * np.asarray(area_ratio, dtype=float) ** -0.9 * sigma)


def adiabatic_wall_temperature(stagnation_temperature: float, mach: Any, gamma: Any, prandtl: float) -> Any:
    """Recovery temperature with the turbulent recovery factor Pr^(1/3)."""
    g = (np.asarray(gamma) - 1.0) / 2.0 * np.asarray(mach) ** 2
    return stagnation_temperature * (1.0 + prandtl ** (1.0 / 3.0) * g) / (1.0 + g)


@dataclass
class HotGas:
    """Gas-side boundary condition on the axial stations ``x`` (injector to exit).

    calibration          factor on h_g
    film_effectiveness   eta in T_aw,eff = T_aw - eta (T_aw - film_temperature); 0 = no film cooling
    gas_emissivity       grey emissivity of the combustion gas for q_rad = eps sigma (T^4 - T_w^4); 0 = off
    """

    x: np.ndarray
    radius: np.ndarray
    area_ratio: np.ndarray
    mach: np.ndarray
    gamma: np.ndarray
    gas_temperature: np.ndarray  # static, K
    stagnation_temperature: float
    adiabatic_wall_temperature: np.ndarray
    h_reference: np.ndarray  # h_g without sigma, W/(m^2 K)
    calibration: float = 1.0
    film_effectiveness: float = 0.0
    film_temperature: float = 0.0
    gas_emissivity: float = 0.0

    @classmethod
    def from_config(cls, cfg: RocketConfig, *, x: Any = None, n: int = 300, frozen: bool = True, engine: Any = None,
                    **options: float) -> HotGas:
        """Build from CEA and the contour. ``engine`` accepts the tuple of :func:`design_engine`."""
        comb, size, contour, flow = engine or design_engine(cfg)
        x = contour.grid(n) if x is None else np.asarray(x, dtype=float)
        f = flow.along(contour, x)
        chamber = comb.state("chamber")
        tr = chamber.frozen if frozen else chamber.equilibrium
        eff = cfg.engine.cstar_efficiency**2  # T_0 ~ c*^2 (SP-125, sample calculation 4-3)
        t0 = chamber.temperature * eff
        h = bartz_coefficient(
            throat_diameter=2 * size.throat_radius,
            curvature_radius=0.5 * (contour.upstream_radius + contour.downstream_radius),
            chamber_pressure=comb.chamber_pressure, cstar=comb.performance.cstar_delivered,
            cp=tr.cp, viscosity=tr.viscosity, prandtl=tr.prandtl, area_ratio=f["area_ratio"])
        return cls(x=x, radius=f["radius"], area_ratio=f["area_ratio"], mach=f["mach"], gamma=f["gamma"],
                   gas_temperature=f["temperature"] * eff, stagnation_temperature=t0,
                   adiabatic_wall_temperature=adiabatic_wall_temperature(t0, f["mach"], f["gamma"], tr.prandtl),
                   h_reference=h, **options)

    @property
    def driving_temperature(self) -> np.ndarray:
        """Adiabatic wall temperature including film cooling."""
        return self.adiabatic_wall_temperature - self.film_effectiveness * (
            self.adiabatic_wall_temperature - self.film_temperature)

    def h(self, wall_temperature: Any) -> np.ndarray:
        """h_g(x) in W/(m^2 K) for a hot-wall temperature (scalar or one value per station)."""
        return self.calibration * self.h_reference * bartz_sigma(
            wall_temperature, self.stagnation_temperature, self.mach, self.gamma)

    def convective_flux(self, wall_temperature: Any) -> np.ndarray:
        return self.h(wall_temperature) * (self.driving_temperature - wall_temperature)

    def radiative_flux(self, wall_temperature: Any) -> np.ndarray:
        return self.gas_emissivity * STEFAN_BOLTZMANN * (self.gas_temperature**4 - np.asarray(wall_temperature) ** 4)

    def heat_flux(self, wall_temperature: Any) -> np.ndarray:
        """Total heat flux into the wall, W/m^2."""
        return self.convective_flux(wall_temperature) + self.radiative_flux(wall_temperature)

    def heat_load(self, wall_temperature: Any) -> float:
        """Heat flow (W) through the whole wall, integrated over the wetted contour length."""
        ds = np.hypot(np.diff(self.x), np.diff(self.radius))
        g = self.heat_flux(wall_temperature) * 2 * np.pi * self.radius
        return float(np.sum(0.5 * (g[1:] + g[:-1]) * ds))
