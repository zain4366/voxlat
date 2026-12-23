"""1D regenerative cooling with rectangular channels (Task R3).

Steady model on axial stations. Per station: gas-side flux (Bartz or imposed) = conduction through the liner =
convection into the channel, with the ribs as fins and an adiabatic close-out. Along the coolant path:
enthalpy balance and momentum balance (friction, acceleration) with real-fluid properties.

Nusselt correlations (bulk properties unless a subscript says otherwise)
  gnielinski   (f/8)(Re-1000)Pr / (1 + 12.7 sqrt(f/8)(Pr^(2/3)-1)), rough friction factor. V. Gnielinski,
               Int. Chem. Eng. 16, 1976.
  jackson      0.0183 Re^0.82 Pr^0.5 (rho_w/rho_b)^0.3 (cp_avg/cp_b)^n, n from T_b, T_w, T_pc. J. D. Jackson & W. B. Hall, 1979.
  bishop       0.0069 Re^0.9 Pr_avg^0.66 (rho_w/rho_b)^0.43 (1 + 2.4 D/x). A. A. Bishop et al., WCAP-2056, 1964.
  calibrated   gnielinski times (rho_w/rho_b)^a (cp_avg/cp_b)^b, fitted to methane test data (CALIBRATED_EXPONENTS). Default.
Jackson and Bishop carry property-ratio corrections for supercritical fluids. The formulas are quoted from memory of the
standard literature and must be checked against the originals before publication.

Corrections: roughness (Norris 1970, h ~ (f/f_smooth)^(0.68 Pr^0.215), ratio capped at 4) for the two smooth-pipe
correlations; entrance 1 + (D/x)^(2/3) for gnielinski and jackson; optional curvature factor
(Re (D/2R)^2)^(+-1/20) of NASA practice, larger on the concave (throat) side.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from voxlat.rocket.fluid import RealFluid

__all__ = ["CORRELATIONS", "ChannelGeometry", "RegenResult", "fin_efficiency", "friction_factor", "nusselt", "solve_channels"]

# Fitted to 48 hot-wall temperatures of Haemisch et al. 2019 (scripts/rocket_r3_validation.py): (0.16, 0.86) with an equal
# flow split, (0.22, 0.84) with the reported one; the mean is used. Leave-one-test-out error 42-53 K rms.
CALIBRATED_EXPONENTS = (0.19, 0.85)
CORRELATIONS = ("gnielinski", "jackson", "bishop", "calibrated")


def property_factor(bulk: dict[str, np.ndarray], wall: dict[str, np.ndarray], exponents: tuple[float, float]) -> np.ndarray:
    """(rho_w/rho_b)^a (cp_avg/cp_b)^b with cp_avg = (h_w - h_b)/(T_w - T_b): supercritical correction of a
    constant-property Nu."""
    return (wall["density"] / bulk["density"]) ** exponents[0] * (_cp_average(bulk, wall) / bulk["cp"]) ** exponents[1]


def _cp_average(bulk: dict[str, np.ndarray], wall: dict[str, np.ndarray]) -> np.ndarray:
    dt = wall["temperature"] - bulk["temperature"]
    ok = np.abs(dt) > 1e-6
    return np.where(ok, (wall["enthalpy"] - bulk["enthalpy"]) / np.where(ok, dt, 1.0), bulk["cp"])


def friction_factor(re: Any, relative_roughness: Any = 0.0) -> Any:
    """Darcy friction factor: Haaland for turbulent flow, 64/Re below 2300."""
    re = np.maximum(np.asarray(re, dtype=float), 1.0)
    turb = (-1.8 * np.log10((np.asarray(relative_roughness) / 3.7) ** 1.11 + 6.9 / re)) ** -2
    return np.where(re < 2300.0, 64.0 / re, turb)


def fin_efficiency(h: Any, conductivity: float, thickness: Any, length: Any) -> Any:
    """Straight fin with an adiabatic tip."""
    ml = np.sqrt(2.0 * np.maximum(h, 1e-12) / (conductivity * np.asarray(thickness))) * length
    return np.tanh(ml) / ml


def nusselt(
    correlation: str, bulk: dict[str, np.ndarray], wall: dict[str, np.ndarray], t_pc: Any, *,
    re: Any, relative_roughness: Any = 0.0, entrance: Any = 0.0, exponents: tuple[float, float] | None = None,
) -> np.ndarray:
    """Nu based on the bulk conductivity. ``entrance`` is D_h / distance from the inlet."""
    pr = bulk["prandtl"]
    if correlation in ("gnielinski", "calibrated"):
        f = friction_factor(re, relative_roughness) / 8.0
        nu = f * (re - 1000.0) * pr / (1.0 + 12.7 * np.sqrt(f) * (pr ** (2.0 / 3.0) - 1.0))
        nu = np.maximum(nu, 4.36) * (1.0 + np.asarray(entrance) ** (2.0 / 3.0))
        return nu if correlation == "gnielinski" else nu * property_factor(bulk, wall, exponents or CALIBRATED_EXPONENTS)
    cp_avg = _cp_average(bulk, wall)
    rough = np.minimum(friction_factor(re, relative_roughness) / friction_factor(re), 4.0) ** (0.68 * pr**0.215)
    if correlation == "jackson":
        tb, tw = bulk["temperature"] / t_pc, wall["temperature"] / t_pc
        n = np.full(np.shape(re), 0.4)
        n = np.where((tb <= 1.0) & (tw > 1.0), 0.4 + 0.2 * (tw - 1.0), n)
        n = np.where((tb > 1.0) & (tb < 1.2) & (tw > tb), 0.4 + 0.2 * (tw - 1.0) * (1.0 - 5.0 * (tb - 1.0)), n)
        nu = 0.0183 * re**0.82 * pr**0.5 * (wall["density"] / bulk["density"]) ** 0.3 * (cp_avg / bulk["cp"]) ** n
        return nu * rough * (1.0 + np.asarray(entrance) ** (2.0 / 3.0))
    if correlation == "bishop":
        pr_avg = cp_avg * bulk["viscosity"] / bulk["conductivity"]
        nu = 0.0069 * re**0.9 * pr_avg**0.66 * (wall["density"] / bulk["density"]) ** 0.43
        return nu * rough * (1.0 + 2.4 * np.asarray(entrance))
    raise ValueError(f"correlation must be one of {CORRELATIONS}, got {correlation!r}")


@dataclass(frozen=True)
class ChannelGeometry:
    """Channels on stations ordered **along the coolant flow**. Arrays or scalars; SI units.

    path        distance along the wall from the coolant inlet
    radius      hot-gas-side wall radius
    channels    number of channels around the circumference (``arc`` of it)
    arc         fraction of the circumference that is modelled (1 = full chamber)
    curvature   signed 1/R of the heated wall seen by the coolant (m^-1), positive = concave (enhanced); 0 = straight
    """

    path: np.ndarray
    radius: Any
    width: Any
    height: Any
    channels: int
    liner_thickness: Any
    conductivity: float
    roughness: float = 0.0
    arc: float = 1.0
    curvature: Any = 0.0

    def __post_init__(self) -> None:
        s = np.asarray(self.path, dtype=float)
        if s.ndim != 1 or s.size < 3 or np.any(np.diff(s) <= 0):
            raise ValueError("path must be increasing with at least 3 stations")
        for name in ("radius", "width", "height", "liner_thickness", "curvature"):
            object.__setattr__(self, name, np.broadcast_to(np.asarray(getattr(self, name), dtype=float), s.shape))
        object.__setattr__(self, "path", s)
        if np.any(self.width <= 0) or np.any(self.height <= 0) or np.any(self.rib <= 0):
            raise ValueError("channel width, height and rib thickness must be positive")

    @property
    def hot_width(self) -> np.ndarray:
        """Hot-gas-side perimeter per channel."""
        return 2 * np.pi * self.radius * self.arc / self.channels

    @property
    def rib(self) -> np.ndarray:
        """Rib thickness at the channel floor."""
        return 2 * np.pi * (self.radius + self.liner_thickness) * self.arc / self.channels - self.width

    @property
    def flow_area(self) -> np.ndarray:
        return self.width * self.height

    @property
    def hydraulic_diameter(self) -> np.ndarray:
        return 2 * self.width * self.height / (self.width + self.height)


@dataclass(frozen=True)
class RegenResult:
    """Profiles along the coolant path (index 0 = coolant inlet)."""

    path: np.ndarray
    hot_wall_temperature: np.ndarray  # K
    cold_wall_temperature: np.ndarray  # K, channel floor
    coolant_temperature: np.ndarray
    coolant_pressure: np.ndarray
    coolant_enthalpy: np.ndarray
    heat_flux: np.ndarray  # W/m^2 on the hot-gas side
    h_coolant: np.ndarray  # W/(m^2 K)
    reynolds: np.ndarray
    mass_flux: np.ndarray
    fin_efficiency: np.ndarray
    heat_load: float  # W, whole arc
    pressure_drop: float  # Pa
    energy_error: float  # relative
    iterations: int
    converged: bool

    @property
    def flux_ratio(self) -> np.ndarray:
        """q/G in J/kg, the deterioration parameter."""
        return self.heat_flux / self.mass_flux


def _first_root(f: Callable[[np.ndarray], np.ndarray], lo: np.ndarray, hi: np.ndarray, n: int = 32, it: int = 26) -> np.ndarray:
    """Smallest root of f per station (f(lo) < 0): scan, then bisection. Returns ``hi`` where f stays negative."""
    s = np.linspace(0.0, 1.0, n) ** 1.5
    a, b, open_ = lo.copy(), hi.copy(), np.ones(lo.shape, dtype=bool)
    prev = lo.copy()
    for si in s[1:]:
        t = lo + si * (hi - lo)
        hit = open_ & (f(t) >= 0)
        a, b = np.where(hit, prev, a), np.where(hit, t, b)
        open_ &= ~hit
        prev = t
        if not open_.any():
            break
    for _ in range(it):
        m = 0.5 * (a + b)
        pos = f(m) >= 0
        a, b = np.where(pos, a, m), np.where(pos, m, b)
    return np.where(open_, hi, 0.5 * (a + b))


def _trapz_cumulative(f: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])


def solve_channels(
    geometry: ChannelGeometry, fluid: RealFluid, *, mass_flow: float, inlet_temperature: float, inlet_pressure: float,
    hot_flux: Callable[[np.ndarray], np.ndarray], correlation: str = "calibrated", max_wall_temperature: float = 1190.0,
    exponents: tuple[float, float] | None = None, entrance_offset: float = 0.0, tol: float = 1e-6, max_iterations: int = 60, relaxation: float = 0.8,
) -> RegenResult:
    """Solve the coupled wall and coolant profiles.

    ``mass_flow`` is the flow through all channels of the arc. ``hot_flux(T_hot_wall)`` returns the flux per station
    (in coolant order); for an imposed flux ignore the argument. ``entrance_offset`` is unheated length before the inlet.
    """
    g, s = geometry, geometry.path
    area, dh = g.flow_area, g.hydraulic_diameter
    G = mass_flow / (g.channels * area)
    resist = g.radius * np.log1p(g.liner_thickness / g.radius) / g.conductivity  # per hot-side area
    h_in = float(fluid.enthalpy(inlet_temperature, inlet_pressure))
    ent = dh / np.maximum(s + entrance_offset, 0.5 * dh)
    rel_rough = g.roughness / dh

    p = np.full(s.shape, float(inlet_pressure))
    q = hot_flux(np.full(s.shape, 600.0)) * np.ones_like(s)
    t_floor = np.full(s.shape, 500.0)
    converged, it = False, 0
    for it in range(1, max_iterations + 1):  # noqa: B007
        # heat enters over the wetted wall length, which is the path length
        enthalpy = h_in + _trapz_cumulative(q * g.hot_width, s) * g.channels / mass_flow
        b = fluid.bulk(enthalpy, p)
        re = G * dh / b["viscosity"]
        f = friction_factor(re, rel_rough)
        v = G / b["density"]
        # momentum in a channel of varying area: dp = -friction - rho v dv; the inlet value is the static pressure
        dp = _trapz_cumulative(f * G**2 / (2 * b["density"] * dh), s) + _trapz_cumulative(G, v)
        p_new = inlet_pressure - dp
        if np.any(p_new < fluid.pressure_range[0]):
            raise ValueError("coolant pressure falls below the property table: pressure drop too large")
        t_pc = fluid.pseudocritical_temperature(p)
        bend = np.where(g.curvature == 0.0, 1.0,
                        np.maximum(re * (0.5 * dh * np.abs(g.curvature)) ** 2, 1.0) ** (np.sign(g.curvature) / 20.0))

        def coolant_side(tw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            w = fluid.wall(tw, p)  # noqa: B023
            hc = nusselt(correlation, b, w, t_pc, re=re, relative_roughness=rel_rough, entrance=ent, exponents=exponents)  # noqa: B023
            hc = hc * bend * b["conductivity"] / dh  # noqa: B023
            eta = fin_efficiency(hc, g.conductivity, g.rib, g.height)
            q_hot = hc * (tw - b["temperature"]) * (g.width + 2 * eta * g.height) / g.hot_width  # noqa: B023
            return q_hot, hc, eta

        def residual(tw: np.ndarray) -> np.ndarray:
            qc = coolant_side(tw)[0]
            return qc - hot_flux(tw + qc * resist)

        t_floor = _first_root(residual, b["temperature"] + 1e-3, np.full(s.shape, max_wall_temperature))
        q_side, hc, eta = coolant_side(t_floor)
        q_new = hot_flux(t_floor + q_side * resist) * np.ones_like(s)
        change = max(float(np.max(np.abs(q_new - q)) / np.max(np.abs(q_new))), float(np.max(np.abs(p_new - p))) / inlet_pressure)
        q = q + relaxation * (q_new - q)
        p = p + relaxation * (p_new - p)
        if change < tol:
            converged = True
            break
    load = float(np.sum(0.5 * (q[1:] * g.hot_width[1:] + q[:-1] * g.hot_width[:-1]) * np.diff(s)) * g.channels)
    side = q_side * g.hot_width * g.channels
    absorbed = float(_trapz_cumulative(side, s)[-1])
    gained = float(mass_flow * (enthalpy[-1] - h_in))
    return RegenResult(
        path=s, hot_wall_temperature=t_floor + q * resist, cold_wall_temperature=t_floor, coolant_temperature=b["temperature"],
        coolant_pressure=p, coolant_enthalpy=enthalpy, heat_flux=q, h_coolant=hc, reynolds=re, mass_flux=G, fin_efficiency=eta,
        heat_load=load, pressure_drop=float(p[0] - p[-1]), energy_error=max(abs(absorbed / load - 1), abs(gained / load - 1)),
        iterations=it, converged=converged,
    )
