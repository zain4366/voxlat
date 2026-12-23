"""Chamber sizing, wall contour and 1D nozzle flow (Task R1).

Axial coordinate x: 0 at the throat, negative towards the injector, SI units.

Contour (injector to exit): cylinder, shoulder arc, cone, upstream throat arc, downstream
throat arc, parabola. The parabola is the quadratic Bezier curve fixed by the wall angles
theta_n and theta_e (Rao's parabolic approximation), laid out as in Huzel & Huang,
*Design of Liquid Propellant Rocket Engines*, NASA SP-125, 1971, sample calculation 4-2.

Flow: quasi-1D isentropic flow with variable gamma. Along the CEA equilibrium isentrope
d(rho)/rho = dp/(gamma p) and u du = -dp/rho hold exactly for the isentropic exponent
gamma(p), so the area ratio follows from mass conservation without a perfect-gas relation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from voxlat.rocket.combustion import G0, R_UNIVERSAL, Combustion, ExpansionPath
from voxlat.rocket.config import RocketConfig

__all__ = ["Contour", "EngineSize", "NozzleFlow", "area_ratio_perfect_gas", "build_contour", "design_engine",
           "rao_angles", "size_engine"]

# Wall angles (deg) of an 80 % length bell against area ratio. Digitization of Rao's chart that is in common use
# (the original chart is Fig. 4-14 of NASA SP-125). SP-125 reads 27.4 / 9.8 deg at an area ratio of 14.
_RAO_EPS = np.array([4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 100.0])
_RAO_THETA_N = np.array([21.5, 23.0, 26.3, 28.8, 30.0, 31.0, 31.5, 33.5])
_RAO_THETA_E = np.array([14.0, 13.0, 11.0, 9.0, 8.5, 8.0, 7.5, 7.0])


def rao_angles(expansion_ratio: float) -> tuple[float, float]:
    """(theta_n, theta_e) in deg for an 80 % bell, interpolated in log(area ratio)."""
    if not _RAO_EPS[0] <= expansion_ratio <= _RAO_EPS[-1]:
        raise ValueError(f"area ratio {expansion_ratio:.2f} is outside the wall-angle data [4, 100]")
    x = math.log(expansion_ratio)
    return float(np.interp(x, np.log(_RAO_EPS), _RAO_THETA_N)), float(np.interp(x, np.log(_RAO_EPS), _RAO_THETA_E))


@dataclass(frozen=True)
class EngineSize:
    mass_flow: float  # kg/s
    fuel_flow: float
    oxidizer_flow: float
    throat_radius: float  # m
    chamber_radius: float
    exit_radius: float
    chamber_volume: float  # m^3, injector to throat (L* A_t)

    @property
    def throat_area(self) -> float:
        return math.pi * self.throat_radius**2


def size_engine(cfg: RocketConfig, combustion: Combustion | None = None) -> EngineSize:
    """Flow rate and radii from the delivered sea-level thrust."""
    comb = combustion or Combustion(cfg)
    p = comb.performance
    mdot = cfg.engine.thrust_sea_level / (p.isp_sea_level_delivered * G0)
    at = mdot * p.cstar_delivered / comb.chamber_pressure
    rt = math.sqrt(at / math.pi)
    fuel = mdot / (1.0 + comb.mixture_ratio)
    return EngineSize(mdot, fuel, mdot - fuel, rt, rt * math.sqrt(cfg.chamber.contraction_ratio),
                      rt * math.sqrt(p.expansion_ratio), cfg.chamber.characteristic_length * at)


@dataclass(frozen=True)
class Contour:
    """Hot-gas wall r(x). ``breaks`` are the x positions where the segments meet."""

    throat_radius: float
    chamber_radius: float
    exit_radius: float
    upstream_radius: float  # curvature radius of the throat arcs, m
    downstream_radius: float
    shoulder_radius: float
    half_angle: float  # rad
    theta_n: float  # rad
    theta_e: float  # rad
    breaks: tuple[float, ...]  # injector, cylinder end, cone start, cone end, throat, N, exit

    @property
    def x_injector(self) -> float:
        return self.breaks[0]

    @property
    def x_exit(self) -> float:
        return self.breaks[-1]

    @property
    def length(self) -> float:
        return self.x_exit - self.x_injector

    def _bezier(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xn, xe = self.breaks[5], self.breaks[6]
        rn = self.throat_radius + self.downstream_radius * (1 - math.cos(self.theta_n))
        mn, me = math.tan(self.theta_n), math.tan(self.theta_e)
        xq = (self.exit_radius - rn + mn * xn - me * xe) / (mn - me)
        return np.array([xn, rn]), np.array([xq, rn + mn * (xq - xn)]), np.array([xe, self.exit_radius])

    def _evaluate(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        tol = 1e-9 * self.length
        if np.any(x < self.x_injector - tol) or np.any(x > self.x_exit + tol):
            raise ValueError("x lies outside the contour")
        x = np.clip(x, self.x_injector, self.x_exit)
        _, x1, x2, x3, x4, x5, _ = self.breaks
        rt, ru, rd, rs = self.throat_radius, self.upstream_radius, self.downstream_radius, self.shoulder_radius
        r, dr = np.full_like(x, self.chamber_radius), np.zeros_like(x)

        m = (x > x1) & (x <= x2)  # shoulder arc
        root = np.sqrt(rs**2 - (x[m] - x1) ** 2)
        r[m], dr[m] = self.chamber_radius - rs + root, -(x[m] - x1) / root
        m = (x > x2) & (x <= x3)  # cone
        slope = math.tan(self.half_angle)
        r[m], dr[m] = rt + ru * (1 - math.cos(self.half_angle)) + slope * (x3 - x[m]), -slope
        for m, rc in (((x > x3) & (x <= x4), ru), ((x > x4) & (x <= x5), rd)):  # throat arcs
            root = np.sqrt(rc**2 - x[m] ** 2)
            r[m], dr[m] = rt + rc - root, x[m] / root
        m = x > x5  # parabola
        p0, p1, p2 = self._bezier()
        a, b, c = p0[0] - 2 * p1[0] + p2[0], 2 * (p1[0] - p0[0]), p0[0] - x[m]
        t = 2 * -c / (b + np.sqrt(np.maximum(b * b - 4 * a * c, 0.0)))
        r[m] = (1 - t) ** 2 * p0[1] + 2 * t * (1 - t) * p1[1] + t**2 * p2[1]
        d = 2 * (1 - t)[:, None] * (p1 - p0) + 2 * t[:, None] * (p2 - p1)
        dr[m] = d[:, 1] / d[:, 0]
        return r, dr

    def radius(self, x: Any) -> Any:
        r = self._evaluate(np.atleast_1d(x))[0]
        return float(r[0]) if np.ndim(x) == 0 else r

    def slope(self, x: Any) -> Any:
        """dr/dx of the wall."""
        s = self._evaluate(np.atleast_1d(x))[1]
        return float(s[0]) if np.ndim(x) == 0 else s

    def area_ratio(self, x: Any) -> Any:
        """A(x) / A_t."""
        return (self.radius(x) / self.throat_radius) ** 2

    def grid(self, n: int = 400) -> np.ndarray:
        """About n axial points that include every segment boundary; at least 5 per segment, throat refined."""
        b = np.array(self.breaks)
        weight = np.diff(b) * np.array([1.0, 1.5, 1.5, 3.0, 4.0, 1.5])
        counts = np.maximum(np.round(n * weight / weight.sum()).astype(int), 4)
        parts = [np.linspace(b[i], b[i + 1], k, endpoint=False) for i, k in enumerate(counts)]
        return np.concatenate([*parts, b[-1:]])

    def volume(self, x0: float, x1: float, n: int = 20001) -> float:
        x = np.linspace(x0, x1, n)
        return float(np.trapezoid(math.pi * self.radius(x) ** 2, x))


def build_contour(
    throat_radius: float, chamber_radius: float, exit_radius: float, chamber_volume: float, *,
    half_angle_deg: float = 30.0, shoulder_ratio: float = 0.5, upstream_ratio: float = 1.5,
    downstream_ratio: float = 0.382, length_fraction: float = 0.8, angles_deg: tuple[float, float] | None = None,
) -> Contour:
    """Contour from the main radii. ``chamber_volume`` is measured from the injector to the throat."""
    rt, rc, re = throat_radius, chamber_radius, exit_radius
    beta = math.radians(half_angle_deg)
    ru, rd, rs = upstream_ratio * rt, downstream_ratio * rt, shoulder_ratio * rc
    theta_n, theta_e = (math.radians(a) for a in (angles_deg or rao_angles((re / rt) ** 2)))
    r3 = rt + ru * (1 - math.cos(beta))
    r2 = rc - rs * (1 - math.cos(beta))
    if r2 <= r3:
        raise ValueError("the shoulder and throat arcs overlap: reduce shoulder_ratio or the half angle")
    x3 = -ru * math.sin(beta)
    x2 = x3 - (r2 - r3) / math.tan(beta)
    x1 = x2 - rs * math.sin(beta)
    alpha = math.radians(15.0)
    x_exit = length_fraction * (rt * (re / rt - 1) + rd * (1 / math.cos(alpha) - 1)) / math.tan(alpha)

    def make(x0: float) -> Contour:
        return Contour(rt, rc, re, ru, rd, rs, beta, theta_n, theta_e,
                       (x0, x1, x2, x3, 0.0, rd * math.sin(theta_n), x_exit))

    cylinder = (chamber_volume - make(x1 - rc).volume(x1, 0.0)) / (math.pi * rc**2)
    if cylinder <= 0:
        raise ValueError("the converging section alone exceeds the chamber volume: raise L* or the half angle")
    return make(x1 - cylinder)


def area_ratio_perfect_gas(mach: Any, gamma: float) -> Any:
    """A / A* of a perfect gas."""
    m = np.asarray(mach, dtype=float)
    return (2 / (gamma + 1) * (1 + (gamma - 1) / 2 * m**2)) ** ((gamma + 1) / (2 * (gamma - 1))) / m


class NozzleFlow:
    """Quasi-1D isentropic flow with variable gamma along an :class:`ExpansionPath`."""

    def __init__(self, path: ExpansionPath, n: int = 4000):
        lp0, lp = math.log(path.pressure[0]), np.log(path.pressure)
        # quadratic spacing: resolves the low-speed end, where M ~ sqrt(p0 - p)
        s = lp0 - (lp0 - lp[-1]) * np.linspace(0.0, 1.0, n) ** 2
        order = np.argsort(lp)
        gamma, molar, temp = (np.interp(s, lp[order], v[order]) for v in (path.gamma, path.molar_mass, path.temperature))
        rho0 = path.pressure[0] * path.molar_mass[0] / (R_UNIVERSAL * path.temperature[0])

        def cumulative(f: np.ndarray, x: np.ndarray) -> np.ndarray:
            return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])

        p = np.exp(s)
        rho = rho0 * np.exp(cumulative(1.0 / gamma, s))
        u = np.sqrt(np.maximum(-2.0 * cumulative(p / rho, s), 0.0))
        mach = u / np.sqrt(gamma * p / rho)
        flux = rho * u
        it = int(np.argmax(flux))
        self.throat_flux = float(flux[it])  # kg/(m^2 s), ideal p_c / c*
        self.throat_pressure = float(p[it])
        self._it = it
        with np.errstate(divide="ignore"):
            self._area = self.throat_flux / flux
        self._v = {"pressure": p, "temperature": temp, "density": rho, "velocity": u, "mach": mach,
                   "gamma": gamma, "molar_mass": molar}

    def at_area_ratio(self, area_ratio: Any, supersonic: Any) -> dict[str, np.ndarray]:
        """Flow variables at A/A_t; ``supersonic`` selects the branch (scalar or array)."""
        a = np.atleast_1d(np.asarray(area_ratio, dtype=float))
        sup = np.broadcast_to(np.asarray(supersonic, dtype=bool), a.shape)
        if np.any(a < 1.0 - 1e-9):
            raise ValueError("area ratio below 1")
        if np.any(a[sup] > self._area[-1]):
            raise ValueError("area ratio beyond the expansion path")
        it = self._it
        # flux deficit is quadratic in distance from the throat, so interpolate on its square root
        w = np.sqrt(np.maximum(1.0 - 1.0 / self._area, 0.0))
        wa = np.sqrt(np.maximum(1.0 - 1.0 / a, 0.0))
        out = {}
        for k, v in self._v.items():
            low = np.interp(wa, w[: it + 1][::-1], v[: it + 1][::-1])
            high = np.interp(wa, w[it:], v[it:])
            out[k] = np.where(sup, high, low)
        return out

    def along(self, contour: Contour, x: Any) -> dict[str, np.ndarray]:
        """Flow variables along the contour (subsonic for x < 0, supersonic for x > 0)."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        a = np.maximum(contour.area_ratio(x), 1.0)
        return {"x": x, "radius": contour.radius(x), "area_ratio": a, **self.at_area_ratio(a, x > 0)}

    def thrust_coefficient(self, expansion_ratio: float, chamber_pressure: float, ambient_pressure: float = 0.0) -> float:
        e = self.at_area_ratio(expansion_ratio, True)
        momentum = self.throat_flux * float(e["velocity"][0]) / chamber_pressure
        return momentum + (float(e["pressure"][0]) - ambient_pressure) / chamber_pressure * expansion_ratio


def design_engine(cfg: RocketConfig) -> tuple[Combustion, EngineSize, Contour, NozzleFlow]:
    """CEA, sizing, contour and flow of the reference engine in one call."""
    comb = Combustion(cfg)
    size = size_engine(cfg, comb)
    contour = build_contour(
        size.throat_radius, size.chamber_radius, size.exit_radius, size.chamber_volume,
        half_angle_deg=cfg.chamber.convergence_half_angle, shoulder_ratio=cfg.chamber.shoulder_radius_ratio,
        upstream_ratio=cfg.nozzle.throat_radius_upstream, downstream_ratio=cfg.nozzle.throat_radius_downstream,
        length_fraction=cfg.nozzle.length_fraction,
    )
    return comb, size, contour, NozzleFlow(comb.expansion_path)
