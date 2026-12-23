"""Typed, frozen access to the VoxLat-R reference engine (``configs/rocket_reference.yaml``).

Same pattern as :mod:`voxlat.utils.config`: SI units, unknown or missing keys are
rejected, numbers are coerced to ``float`` and basic physical consistency is checked.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from voxlat.utils.config import ConfigError, ManufacturingConfig, Range, _build, _deep_merge
from voxlat.utils.paths import configs_dir

__all__ = [
    "EngineConfig",
    "ChamberConfig",
    "NozzleConfig",
    "RocketCoolantConfig",
    "LinerConfig",
    "RocketJacketConfig",
    "RocketDesignBounds",
    "RocketConfig",
    "METHANE_CRITICAL_PRESSURE",
    "default_rocket_config_path",
    "load_rocket_config",
]

KELVIN = 273.15
METHANE_CRITICAL_PRESSURE = 4.5992e6  # Pa (CoolProp 8.1, Setzmann & Wagner equation of state)


@dataclass(frozen=True)
class EngineConfig:
    oxidizer: str
    fuel: str
    thrust_sea_level: float  # N
    chamber_pressure: float  # Pa
    mixture_ratio: float  # O/F by mass
    cstar_efficiency: float
    nozzle_efficiency: float
    ambient_pressure: float  # Pa


@dataclass(frozen=True)
class ChamberConfig:
    characteristic_length: float  # m, L*
    contraction_ratio: float  # A_c / A_t
    convergence_half_angle: float  # deg
    shoulder_radius_ratio: float  # fillet radius / chamber radius


@dataclass(frozen=True)
class NozzleConfig:
    contour: str  # only "rao_parabolic" is defined
    exit_pressure: float  # Pa
    length_fraction: float  # of the 15 deg cone; only 0.8 has wall-angle data
    throat_radius_upstream: float  # / throat radius
    throat_radius_downstream: float  # / throat radius


@dataclass(frozen=True)
class RocketCoolantConfig:
    fluid: str
    flow_direction: str  # only "counterflow" is defined
    fuel_fraction: float
    inlet_temperature: float  # K
    inlet_pressure: float  # Pa
    inlet_pressure_sweep: tuple[float, ...]  # Pa
    min_outlet_pressure: float  # Pa


@dataclass(frozen=True)
class LinerConfig:
    """Liner alloy. The ``*_fit`` tuples are (a, b, c) of a T^2 + b T + c, T in degC."""

    name: str
    thickness: float  # m
    thickness_range: Range  # m
    conductivity: float  # W/(m K)
    density: float  # kg/m^3
    poisson_ratio: float
    thermal_expansion: float  # 1/K
    assembly_temperature: float  # K
    min_cycles: float
    max_hot_wall_temperature: float  # K
    youngs_modulus_fit: tuple[float, ...]  # Pa
    yield_strength_fit: tuple[float, ...]  # Pa
    ultimate_strength_fit: tuple[float, ...]  # Pa
    lcf_coefficient: float  # %
    lcf_exponent: float

    def youngs_modulus(self, temperature: Any) -> Any:
        """E(T) in Pa, temperature in K."""
        return _quadratic(self.youngs_modulus_fit, temperature)

    def yield_strength(self, temperature: Any) -> Any:
        """0.2 % yield strength in Pa, temperature in K."""
        return _quadratic(self.yield_strength_fit, temperature)

    def ultimate_strength(self, temperature: Any) -> Any:
        """Ultimate tensile strength in Pa, temperature in K."""
        return _quadratic(self.ultimate_strength_fit, temperature)

    def lcf_strain_range(self, cycles: Any) -> Any:
        """Total strain range (-, not %) that gives ``cycles`` to failure."""
        n = np.asarray(cycles, dtype=float)
        out = 2.0 * self.lcf_coefficient / 100.0 * n**self.lcf_exponent
        return float(out) if out.ndim == 0 else out

    def lcf_cycles(self, strain_range: Any) -> Any:
        """Cycles to failure for a total strain range (-, not %)."""
        de = np.maximum(np.asarray(strain_range, dtype=float), 1e-9)
        out = (de * 100.0 / (2.0 * self.lcf_coefficient)) ** (1.0 / self.lcf_exponent)
        return float(out) if out.ndim == 0 else out


@dataclass(frozen=True)
class RocketJacketConfig:
    gap: Range  # m, h(x)
    outer_wall_thickness: float  # m


@dataclass(frozen=True)
class RocketDesignBounds:
    relative_density: Range
    blend_w: Range
    cell_size: Range  # m


@dataclass(frozen=True)
class RocketConfig:
    engine: EngineConfig
    chamber: ChamberConfig
    nozzle: NozzleConfig
    coolant: RocketCoolantConfig
    liner: LinerConfig
    jacket: RocketJacketConfig
    design_bounds: RocketDesignBounds
    manufacturing: ManufacturingConfig

    @property
    def cells_across_gap(self) -> Range:
        """Range of N = h / L that the design bounds allow."""
        h, L = self.jacket.gap, self.design_bounds.cell_size
        return Range(h.lo / L.hi, h.hi / L.lo)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __post_init__(self) -> None:
        _validate(self)


def _quadratic(coef: tuple[float, ...], temperature: Any) -> Any:
    t = np.asarray(temperature, dtype=float) - KELVIN
    out = coef[0] * t**2 + coef[1] * t + coef[2]
    return float(out) if out.ndim == 0 else out


def _validate(cfg: RocketConfig) -> None:
    e, ch, nz, c, li, j = cfg.engine, cfg.chamber, cfg.nozzle, cfg.coolant, cfg.liner, cfg.jacket
    b, mf = cfg.design_bounds, cfg.manufacturing
    for name, v in {
        "engine.thrust_sea_level": e.thrust_sea_level,
        "engine.chamber_pressure": e.chamber_pressure,
        "engine.mixture_ratio": e.mixture_ratio,
        "engine.ambient_pressure": e.ambient_pressure,
        "chamber.characteristic_length": ch.characteristic_length,
        "chamber.shoulder_radius_ratio": ch.shoulder_radius_ratio,
        "nozzle.exit_pressure": nz.exit_pressure,
        "nozzle.throat_radius_upstream": nz.throat_radius_upstream,
        "nozzle.throat_radius_downstream": nz.throat_radius_downstream,
        "coolant.inlet_temperature": c.inlet_temperature,
        "liner.thickness": li.thickness,
        "liner.conductivity": li.conductivity,
        "liner.density": li.density,
        "liner.thermal_expansion": li.thermal_expansion,
        "liner.assembly_temperature": li.assembly_temperature,
        "liner.min_cycles": li.min_cycles,
        "liner.lcf_coefficient": li.lcf_coefficient,
        "jacket.gap.lo": j.gap.lo,
        "jacket.outer_wall_thickness": j.outer_wall_thickness,
        "design_bounds.cell_size.lo": b.cell_size.lo,
        "manufacturing.min_wall_thickness": mf.min_wall_thickness,
        "manufacturing.min_pore_size": mf.min_pore_size,
        "manufacturing.max_density_change_per_cell": mf.max_density_change_per_cell,
    }.items():
        if not v > 0:
            raise ConfigError(f"{name} must be > 0 (got {v})")
    for name, v in {
        "engine.cstar_efficiency": e.cstar_efficiency,
        "engine.nozzle_efficiency": e.nozzle_efficiency,
        "coolant.fuel_fraction": c.fuel_fraction,
    }.items():
        if not 0.0 < v <= 1.0:
            raise ConfigError(f"{name} must be in (0, 1]")
    if ch.contraction_ratio <= 1.0:
        raise ConfigError("chamber.contraction_ratio must be > 1")
    if not 10.0 <= ch.convergence_half_angle <= 60.0:
        raise ConfigError("chamber.convergence_half_angle must be in [10, 60] deg")
    if nz.length_fraction != 0.8:
        raise ConfigError("nozzle.length_fraction: wall-angle data exist only for 0.8")
    if nz.contour != "rao_parabolic":
        raise ConfigError(f"nozzle.contour {nz.contour!r} is not defined")
    if nz.exit_pressure >= e.chamber_pressure:
        raise ConfigError("nozzle.exit_pressure must be below the chamber pressure")
    if c.flow_direction != "counterflow":
        raise ConfigError(f"coolant.flow_direction {c.flow_direction!r} is not defined")
    if c.min_outlet_pressure <= e.chamber_pressure:
        raise ConfigError("coolant.min_outlet_pressure must exceed the chamber pressure (fuel is injected)")
    if c.fluid == "Methane" and c.min_outlet_pressure <= METHANE_CRITICAL_PRESSURE:
        raise ConfigError("coolant.min_outlet_pressure must stay above the critical pressure of methane")
    if not c.inlet_pressure_sweep or min(*c.inlet_pressure_sweep, c.inlet_pressure) <= c.min_outlet_pressure:
        raise ConfigError("coolant inlet pressures must exceed coolant.min_outlet_pressure")
    if not li.thickness_range.contains(li.thickness):
        raise ConfigError("liner.thickness lies outside liner.thickness_range")
    if li.max_hot_wall_temperature <= c.inlet_temperature:
        raise ConfigError("liner.max_hot_wall_temperature must exceed the coolant inlet temperature")
    if not -1.0 < li.poisson_ratio < 0.5:
        raise ConfigError("liner.poisson_ratio must be in (-1, 0.5)")
    for name in ("youngs_modulus_fit", "yield_strength_fit", "ultimate_strength_fit"):
        coef = getattr(li, name)
        if len(coef) != 3:
            raise ConfigError(f"liner.{name} needs three coefficients")
        if _quadratic(coef, li.max_hot_wall_temperature) <= 0:
            raise ConfigError(f"liner.{name} is not positive at the hot-wall limit")
    if li.lcf_exponent >= 0:
        raise ConfigError("liner.lcf_exponent must be negative")
    if not (0.0 < b.relative_density.lo and b.relative_density.hi < 1.0):
        raise ConfigError("design_bounds.relative_density must lie inside (0, 1)")
    if not (0.0 <= b.blend_w.lo and b.blend_w.hi <= 1.0):
        raise ConfigError("design_bounds.blend_w must lie inside [0, 1]")
    if b.cell_size.lo > j.gap.hi:
        raise ConfigError("smallest cell size is larger than the largest jacket gap")


def default_rocket_config_path() -> Path:
    """``$VOXLAT_ROCKET_CONFIG`` if set, otherwise ``<repo>/configs/rocket_reference.yaml``."""
    env = os.environ.get("VOXLAT_ROCKET_CONFIG")
    return Path(env).expanduser().resolve() if env else configs_dir() / "rocket_reference.yaml"


def load_rocket_config(
    path: str | os.PathLike[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> RocketConfig:
    """Load the reference engine; ``overrides`` is merged in before validation."""
    p = Path(path) if path is not None else default_rocket_config_path()
    if not p.is_file():
        raise FileNotFoundError(f"Config not found at {p}. Set VOXLAT_ROCKET_CONFIG or pass the path explicitly.")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{p}: top level must be a mapping")
    if overrides:
        raw = _deep_merge(dict(raw), overrides)
    return _build(RocketConfig, raw, "rocket_config")
