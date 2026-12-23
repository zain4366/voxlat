"""Regenerative cooling jacket filled with a graded TPMS lattice: fast model (Task R6).

Stack from inside to outside: hot gas, liner (constant thickness), lattice-filled gap of height h, outer jacket.
Methane flows along the wall from the nozzle exit to the injector. Per station, with coolant bulk temperature T_b:

    q_hot(T_hw) = (T_hw - T_cw) / R_liner = U (T_cw - T_b)          (referred to the respective radius)
    U_0 = (1 - rho) h_wall + k_eff m tanh(m h),   m^2 = h_sf a_sf / k_eff
    1/U = 1/U_0 + h / (3 k_disp)

The first term of U_0 is the bare liner surface, the second the two-equation energy model of the lattice (solid conducts
away from the liner, exchanges heat with the coolant, adiabatic outer jacket) in closed form. The last term is the
temperature profile of the coolant across the gap, with k_disp = C_disp G_p c_p D_h + k. h_sf comes from the Task R4
closure times the supercritical property factor calibrated in Task R3; k_eff and stiffness from Tasks 2 to 5.
Finite-gap corrections of f and Nu are factors (1 + b / N), N = h / L (Task R5; zero until then).

Along the path: enthalpy balance, and momentum with f from the closure plus acceleration.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from voxlat.optimize.parameterization import DEFAULT_CONSTRAINTS, FastMinCellSize, clamped_bspline_basis
from voxlat.rocket.closures import GapCorrection, TurbulentClosure, bilinear, surface_area
from voxlat.rocket.config import RocketConfig, load_rocket_config
from voxlat.rocket.fluid import coolant
from voxlat.rocket.hotgas import HotGas
from voxlat.rocket.mechanics import WallMechanics, wall_mechanics
from voxlat.rocket.nozzle import design_engine
from voxlat.rocket.regen1d import CALIBRATED_EXPONENTS, _first_root, _trapz_cumulative, friction_factor, property_factor

__all__ = ["ChannelDesign", "ChannelJacket", "Core", "JacketOptions", "JacketResult", "LatticeDesign", "LatticeJacket",
           "lattice_properties"]

FIELDS = ("rho", "w", "cell_size", "gap")


@lru_cache(maxsize=1)
def _property_tables() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """k_eff/k_s, E/E_s, C_nn/E_s and the 99th-percentile stress concentration on a (w, rho) grid from the VoxLat
    surrogate (isotropic cells). The surrogate ends at rho 0.5; 0.55 is a linear extrapolation."""
    from voxlat.surrogates import ClosureModel

    model = ClosureModel.load()
    gw, gr = np.linspace(0, 1, 21), np.append(np.linspace(0.2, 0.5, 13), 0.55)
    W, R = np.meshgrid(gw, gr[:-1], indexing="ij")
    out = model.predict(np.column_stack([W.ravel(), R.ravel(), np.ones(W.size)]), 2e-3, check_bounds="ignore", return_std=False)
    ks, es, kf = model.material["k_s"], model.material["E_s"], model.material["k_f"]
    raw = {
        # remove the (small) parallel conduction through the coolant of the training data
        "k": np.trace(out["k_eff"][0], axis1=1, axis2=2) / 3 / ks - (1 - R.ravel()) * kf / ks,
        "E": out["E_star"][0] / es, "Cnn": out["C_eff"][0][:, 0, 0] / es, "conc": out["loc_uniaxial_x_p99"][0],
    }
    tables = {}
    for name, v in raw.items():
        v = v.reshape(W.shape)
        tables[name] = (gw, gr, np.column_stack([v, v[:, -1] + 2.0 * (v[:, -1] - v[:, -2])]))
    return tables


def lattice_properties(rho: Any, w: Any) -> dict[str, np.ndarray]:
    """Dimensionless effective properties: k (/k_s), E, Cnn (/E_s), conc (peak / macroscopic stress)."""
    return {k: bilinear(t, w, rho) for k, t in _property_tables().items()}


@dataclass(frozen=True)
class LatticeDesign:
    """Cubic B-spline control values along the wall path, coolant inlet (nozzle exit) first. A scalar is a constant field."""

    rho: Any = 0.40
    w: Any = 0.0
    cell_size: Any = 0.0020  # m
    gap: Any = 0.0020  # m

    def fields(self, t: np.ndarray) -> dict[str, np.ndarray]:
        return {name: _spline(getattr(self, name), t) for name in FIELDS}


@dataclass(frozen=True)
class ChannelDesign:
    """Milled channels (baseline C1): constant number; rib thickness and height vary along the path like the lattice fields.
    The channel width is what the ribs leave at the channel floor."""

    rib: Any = 0.0006  # m
    gap: Any = 0.0010  # m, channel height
    channels: int = 100
    roughness: float = 5e-6  # m

    def fields(self, t: np.ndarray) -> dict[str, np.ndarray]:
        return {name: _spline(getattr(self, name), t) for name in ("rib", "gap")}


def _spline(control: Any, t: np.ndarray) -> np.ndarray:
    c = np.atleast_1d(np.asarray(control, dtype=float))
    return np.full(t.shape, c[0]) if c.size == 1 else clamped_bspline_basis(t, c.size) @ c


@dataclass(frozen=True)
class Core:
    """What fills the gap, per station: homogenized properties and closures."""

    rho: np.ndarray  # solid fraction
    a_sf: np.ndarray  # 1/m, fin surface per core volume (without the bare liner surface)
    dh: np.ndarray  # m
    conductivity: np.ndarray  # W/(m K), radial, of the solid network
    modulus_inplane: np.ndarray  # / E of the alloy
    modulus_radial: np.ndarray
    concentration: np.ndarray  # peak stress / macroscopic traction
    span: np.ndarray  # m, unsupported liner width
    friction: Callable[[np.ndarray], np.ndarray]  # f(Re)
    nusselt: Callable[[np.ndarray, np.ndarray], np.ndarray]  # Nu(Re, Pr), constant properties
    cells_across: np.ndarray
    size_ratio: np.ndarray  # smallest printable size / size, <= 1 is printable
    min_cell_size: np.ndarray
    grading: float
    wall_ratio: float = 1.0  # h at the bare liner surface over that of the fins
    dispersion: float = np.inf  # transverse mixing constant; inf: the wall coefficient already holds the whole resistance


@dataclass(frozen=True)
class JacketOptions:
    stations: int = 161
    control_weight: float = 0.5  # spline coordinate: share of the heat-load coordinate, rest is wall length
    wall_ratio: float | None = None  # h_wall / h_sf at the bare liner surface, None: from Task R5 (1.0 without its fit)
    dispersion: float | None = None  # transverse dispersion constant C_disp, None: from Task R5 (0.10 without its fit)
    entrance_loss: float = 0.5  # of the inlet velocity head, sharp-edged entrance
    exponents: tuple[float, float] = CALIBRATED_EXPONENTS
    max_wall_temperature: float = 1190.0
    tol: float = 1e-5
    max_iterations: int = 60
    relaxation: float = 0.7


@dataclass(frozen=True)
class JacketResult:
    """Profiles in coolant order (index 0 = coolant inlet at the nozzle exit) and the scalar outputs."""

    x: np.ndarray
    path: np.ndarray
    fields: dict[str, np.ndarray]
    hot_wall_temperature: np.ndarray
    cold_wall_temperature: np.ndarray
    solid_temperature: np.ndarray  # mean over the gap
    coolant_temperature: np.ndarray
    coolant_pressure: np.ndarray
    heat_flux: np.ndarray
    conductance: np.ndarray  # U, W/(m^2 K)
    h_interstitial: np.ndarray
    fin_efficiency: np.ndarray
    reynolds: np.ndarray
    pore_mass_flux: np.ndarray
    cells_across: np.ndarray  # N = h / L
    min_cell_size: np.ndarray
    mechanics: WallMechanics
    max_hot_wall_temperature: float
    pressure_drop: float
    outlet_temperature: float
    outlet_pressure: float
    heat_load: float
    mass: float
    life_cycles: float
    max_grading: float  # max |d rho / d s| L
    energy_error: float
    iterations: int
    converged: bool
    constraints: dict[str, float] = field(default_factory=dict)  # g <= 0 is satisfied

    @property
    def feasible(self) -> bool:
        return self.converged and all(v <= 1e-9 for v in self.constraints.values())

    def summary(self) -> dict[str, float]:
        names = ("max_hot_wall_temperature", "pressure_drop", "outlet_temperature", "outlet_pressure", "heat_load", "mass",
                 "life_cycles", "max_grading", "energy_error")
        return {n: float(getattr(self, n)) for n in names} | {"feasible": self.feasible}


def _secant(f: Any, x: np.ndarray, lo: np.ndarray, hi: float, steps: int = 3) -> np.ndarray:
    """A few secant steps per station from a good start, kept inside the bracket."""
    a, fa = x, f(x)
    b = np.clip(a - np.sign(fa) * 2.0, lo, hi)
    for _ in range(steps):
        fb = f(b)
        d = fb - fa
        step = np.where(np.abs(d) > 0, fb * (b - a) / np.where(d == 0, 1.0, d), 0.0)
        a, fa, b = b, fb, np.clip(b - np.clip(step, -60.0, 60.0), lo, hi)
    return b


class LatticeJacket:
    """Jacket of the reference engine. Build once, then call :meth:`evaluate` for many designs."""

    def __init__(self, cfg: RocketConfig | None = None, *, closure: TurbulentClosure | None = None, gap: GapCorrection | None = None,
                 options: JacketOptions | None = None, engine: Any = None, **hot_gas_options: float) -> None:
        self.cfg = cfg or load_rocket_config()
        self.options = options or JacketOptions()
        self.closure = closure or TurbulentClosure.load()
        self.gap = gap or GapCorrection.load()
        comb, size, contour, flow = engine or design_engine(self.cfg)
        x = contour.grid(self.options.stations)[::-1]  # nozzle exit first
        self.x, self.radius = x, contour.radius(x)
        self.gas = HotGas.from_config(self.cfg, x=x, engine=(comb, size, contour, flow), **hot_gas_options)
        ds = np.hypot(np.diff(x), np.diff(self.radius))
        self.path = np.concatenate([[0.0], np.cumsum(ds)])
        # design splines use a mix of wall length and heat load, so the narrow throat region gets its own control points
        load = _trapz_cumulative(self.gas.heat_flux(np.full(x.shape, 600.0)) * self.radius, self.path)
        c = self.options.control_weight
        self.t = (1 - c) * self.path / self.path[-1] + c * load / load[-1]
        ratio = flow.along(contour, x)
        self.gas_pressure = ratio["pressure"] if "pressure" in ratio else self._isentropic_pressure()
        self.mass_flow = size.fuel_flow * self.cfg.coolant.fuel_fraction
        self.fluid = coolant(self.cfg.coolant.fluid)
        self.minimum_cell = FastMinCellSize(self.cfg, fine=True)

    def _isentropic_pressure(self) -> np.ndarray:
        g, m = self.gas.gamma, self.gas.mach
        return self.cfg.engine.chamber_pressure * (1 + 0.5 * (g - 1) * m**2) ** (-g / (g - 1))

    def core(self, F: dict[str, np.ndarray]) -> Core:
        o = self.options
        rho, w, L, h = (F[k] for k in FIELDS)
        if np.any(L <= 0) or np.any((rho <= 0) | (rho >= 1)):
            raise ValueError("cell size must be positive and rho inside (0, 1)")
        eff, n, closure, gap = lattice_properties(rho, w), h / L, self.closure, self.gap
        a_sf = surface_area(rho, w) / L
        # Task 11 rules: 1 % margin on the table and no cells next to a pinch-neck valley of the blends
        l_min = self.minimum_cell(w, rho)
        l_min = np.maximum((1 + DEFAULT_CONSTRAINTS["cell_margin"]) * l_min,
                           L * DEFAULT_CONSTRAINTS["valley_wall"] / np.maximum(self.minimum_cell.quad_min_wall(w, rho), 1e-6))
        dh = 4 * (1 - rho) / a_sf
        return Core(
            rho=rho, a_sf=a_sf, dh=dh, conductivity=eff["k"] * self.cfg.liner.conductivity, modulus_inplane=eff["E"],
            modulus_radial=eff["Cnn"], concentration=eff["conc"], span=dh,
            friction=lambda re: closure.friction(re, rho, w) * gap.factor("friction", n, re, rho, w),
            nusselt=lambda re, pr: closure.nusselt(re, pr, rho, w) * gap.factor("nusselt", n, re, rho, w),
            cells_across=n, size_ratio=l_min / L, min_cell_size=l_min,
            grading=float(np.max(np.abs(np.gradient(rho, self.path)) * L)),
            wall_ratio=gap.wall_ratio if o.wall_ratio is None else o.wall_ratio, dispersion=gap.dispersion if o.dispersion is None else o.dispersion)

    def evaluate(self, design: Any, *, mass_flow: float | None = None) -> JacketResult:
        return self._evaluate(design, self.core, mass_flow=mass_flow)

    def _evaluate(self, design: Any, make_core: Callable[..., Core], *, mass_flow: float | None) -> JacketResult:
        cfg, o, s, li = self.cfg, self.options, self.path, self.cfg.liner
        mdot = self.mass_flow if mass_flow is None else float(mass_flow)
        F = design.fields(self.t)
        h = F["gap"]
        if np.any(h <= 0):
            raise ValueError("gap must be positive")
        core = make_core(F)
        rho, a_sf, dh, k_solid = core.rho, core.a_sf, core.dh, core.conductivity
        phi = 1 - rho
        r_cold = self.radius + li.thickness
        area = 2 * np.pi * (r_cold + 0.5 * h) * h
        G = mdot / (area * phi)  # pore mass flux
        resist = self.radius * np.log1p(li.thickness / self.radius) / li.conductivity  # per hot-side area
        ratio = r_cold / self.radius
        perimeter = 2 * np.pi * self.radius
        fluid = self.fluid
        p_in, t_in = cfg.coolant.inlet_pressure, cfg.coolant.inlet_temperature
        h_in = float(fluid.enthalpy(t_in, p_in))
        hot_flux = self.gas.heat_flux

        p = np.full(s.shape, p_in)
        q = hot_flux(np.full(s.shape, 600.0))
        ts = np.full(s.shape, 400.0)
        converged, it, scan = False, 0, True
        tw = ts
        for it in range(1, o.max_iterations + 1):  # noqa: B007
            enthalpy = h_in + _trapz_cumulative(q * perimeter, s) / mdot
            b = fluid.bulk(enthalpy, p)
            re = G * dh / b["viscosity"]
            f = core.friction(re)
            v = G / b["density"]
            # momentum in a passage of varying area: dp = -friction - rho v dv. The inlet pressure is that of the ring manifold, so
            # the entrance costs the velocity head and an entrance loss; the exit velocity head is lost in the outlet ring.
            dp = _trapz_cumulative(f * G**2 / (2 * b["density"] * dh), s) + _trapz_cumulative(G, v) + (
                0.5 * (1 + o.entrance_loss) * G[0] * v[0])
            # properties stop at the table edge; the true (possibly negative) pressure goes into the constraint
            p_true, p_new = p_in - dp, np.clip(p_in - dp, 1.001 * fluid.pressure_range[0], 0.999 * fluid.pressure_range[1])
            h0 = core.nusselt(re, b["prandtl"]) * b["conductivity"] / dh
            r_disp = h / (3 * (core.dispersion * G * b["cp"] * dh + b["conductivity"]))
            tb = b["temperature"]

            def coolant_side(tw: np.ndarray) -> tuple[np.ndarray, ...]:
                h_w = core.wall_ratio * h0 * property_factor(b, fluid.wall(tw, p), o.exponents)  # noqa: B023
                mean = tb + 0.6 * (tw - tb)  # noqa: B023
                for _ in range(3):
                    h_s = h0 * property_factor(b, fluid.wall(mean, p), o.exponents)  # noqa: B023
                    mh = np.sqrt(h_s * a_sf / k_solid) * h
                    eta = np.tanh(mh) / mh
                    mean = tb + eta * (tw - tb)  # noqa: B023
                u = 1 / (1 / (phi * h_w + h_s * a_sf * h * eta) + r_disp)  # noqa: B023
                return u * (tw - tb) * ratio, u, h_s, eta, mean  # noqa: B023

            def residual(tw: np.ndarray) -> np.ndarray:
                qc = coolant_side(tw)[0]
                return qc - hot_flux(tw + qc * resist)

            if scan:
                tw = _first_root(residual, tb + 1e-3, np.full(s.shape, o.max_wall_temperature), n=20, it=20)
            else:
                tw = _secant(residual, tw, tb + 1e-3, o.max_wall_temperature)
            q_side, u, h_s, eta, ts = coolant_side(tw)
            q_new = hot_flux(tw + q_side * resist)
            change = max(float(np.max(np.abs(q_new - q)) / np.max(q_new)), float(np.max(np.abs(p_new - p))) / p_in)
            q, p = q + o.relaxation * (q_new - q), p + o.relaxation * (p_new - p)
            if change < o.tol:
                if scan:
                    converged = True
                    break
                scan = True  # confirm with the full scan that this is the lowest root everywhere
            else:
                scan = False
        hot = tw + q * resist
        load = float(_trapz_cumulative(q * perimeter, s)[-1])
        absorbed = float(_trapz_cumulative(q_side * perimeter, s)[-1])
        gained = float(mdot * (enthalpy[-1] - h_in))

        mech = wall_mechanics(
            li, hot_wall=hot, cold_wall=tw, core_temperature=ts, coolant_temperature=tb, coolant_pressure=p,
            gas_pressure=self.gas_pressure, inner_radius=self.radius, liner_thickness=li.thickness, core_height=h,
            outer_thickness=cfg.jacket.outer_wall_thickness, core_modulus_inplane=core.modulus_inplane * li.youngs_modulus(ts),
            core_modulus_radial=core.modulus_radial * li.youngs_modulus(ts), core_concentration=core.concentration, support_span=core.span)
        mfg, life = cfg.manufacturing, float(np.min(mech.cycles))
        r_out = r_cold + h
        solid = perimeter * li.thickness * (1 + 0.5 * li.thickness / self.radius) + area * rho + 2 * np.pi * (
            r_out + 0.5 * cfg.jacket.outer_wall_thickness) * cfg.jacket.outer_wall_thickness
        t_max = float(np.max(hot))
        g = {
            "hot_wall": t_max / li.max_hot_wall_temperature - 1,
            "cell_size": float(np.max(core.size_ratio)) - 1,
            "grading": core.grading / mfg.max_density_change_per_cell - 1,
            "outlet_pressure": 1 - float(p_true[-1]) / cfg.coolant.min_outlet_pressure,
            "life": 1 - life / li.min_cycles,
            "outer_hoop": float(np.max(mech.outer_hoop_ratio)) - 1,
            "liner_bending": float(np.max(mech.liner_bending_stress / li.yield_strength(hot))) - 1,
            "lattice_stress": float(np.max(mech.core_stress_ratio)) - 1,
        }
        return JacketResult(
            x=self.x, path=s, fields=F, hot_wall_temperature=hot, cold_wall_temperature=tw, solid_temperature=ts,
            coolant_temperature=tb, coolant_pressure=p_true, heat_flux=q, conductance=u, h_interstitial=h_s, fin_efficiency=eta,
            reynolds=re, pore_mass_flux=G, cells_across=core.cells_across, min_cell_size=core.min_cell_size, mechanics=mech,
            max_hot_wall_temperature=t_max, pressure_drop=float(p_in - p_true[-1]), outlet_temperature=float(tb[-1]),
            outlet_pressure=float(p_true[-1]), heat_load=load, mass=float(li.density * _trapz_cumulative(solid, s)[-1]),
            life_cycles=life, max_grading=core.grading, energy_error=max(abs(absorbed / load - 1), abs(gained / load - 1)),
            iterations=it, converged=converged, constraints=g)


class ChannelJacket(LatticeJacket):
    """The same model with rectangular channels as the core: ribs are the fins, closures of Task R3 (Gnielinski, Haaland).

    Gives milled-channel designs exactly the same outputs and checks as lattice designs (Task R7). Curvature and entrance
    effects are left out, as for the lattice. The close-out has the thickness of the outer jacket.
    """

    def evaluate(self, design: ChannelDesign, *, mass_flow: float | None = None) -> JacketResult:
        cfg = self.cfg

        def core(F: dict[str, np.ndarray]) -> Core:
            rib, h = F["rib"], F["gap"]
            floor = 2 * np.pi * (self.radius + cfg.liner.thickness) / design.channels
            pitch = floor * (1 + 0.5 * h / (self.radius + cfg.liner.thickness))  # at mid height
            width = np.maximum(floor - rib, 1e-4)  # too narrow channels are reported through size_ratio
            rho, dh = 1 - width / pitch, 2 * width * h / (width + h)

            def nusselt(re: np.ndarray, pr: np.ndarray) -> np.ndarray:
                f = friction_factor(re, design.roughness / dh) / 8
                nu = f * (re - 1000) * pr / (1 + 12.7 * np.sqrt(f) * (pr ** (2 / 3) - 1))
                return np.maximum(nu, 4.36)

            m = cfg.manufacturing
            return Core(
                rho=rho, a_sf=2 / pitch, dh=dh, conductivity=rho * cfg.liner.conductivity,
                modulus_inplane=0.5 * rho,  # ribs are stiff along the axis only
                modulus_radial=rho, concentration=1 / rho, span=width,
                friction=lambda re: friction_factor(re, design.roughness / dh), nusselt=nusselt, cells_across=h / dh,
                size_ratio=np.maximum(m.min_pore_size / np.minimum(width, h), m.min_wall_thickness / rib),
                min_cell_size=np.full_like(h, np.nan), grading=0.0)

        return self._evaluate(design, core, mass_flow=mass_flow)
