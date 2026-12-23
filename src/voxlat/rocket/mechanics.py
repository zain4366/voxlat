"""Liner thermo-mechanics and fatigue of a cooled wall (Task R6), shared by lattice and milled-channel jackets.

Thin-shell, station-by-station estimate, elastic properties at local mean temperature:

1. Thermal strain. Liner, core (lattice or ribs) and outer jacket share one in-plane strain e in both directions
   (biaxial, no bending). Force balance over the wall gives e; the hot surface then carries the mechanical strain
   e - alpha (T_hw - T_0), compressive. The cycle starts and ends stress free, so this is also the strain range.
2. The von Mises equivalent range uses an effective Poisson ratio between the elastic value and 0.5 from the secant
   modulus of a perfectly plastic wall: factor 1/(1 - nu') (1.5 elastic, 2 fully plastic).
3. Life from the total-strain Coffin-Manson law of the liner alloy.
4. Pressure. Two thin rings (liner and jacket) tied by the radial stiffness of the core: ring displacements, hoop
   stresses and the traction the core carries. Bending of the liner between supports as a clamped strip.

Not included: creep, ratcheting (doghouse failure), axial thrust loads, chill-down transient, end constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from voxlat.rocket.config import LinerConfig

__all__ = ["WallMechanics", "wall_mechanics"]


@dataclass(frozen=True)
class WallMechanics:
    strain_range: np.ndarray  # von Mises equivalent total strain range at the hot surface
    cycles: np.ndarray  # to failure, mean curve
    inplane_strain: np.ndarray  # mechanical, hot surface (negative = compression)
    outer_hoop_stress: np.ndarray  # Pa, pressure only
    outer_hoop_ratio: np.ndarray  # / yield
    liner_hoop_stress: np.ndarray  # Pa, pressure only
    liner_bending_stress: np.ndarray  # Pa
    core_traction: np.ndarray  # Pa, macroscopic, tension positive
    core_stress_ratio: np.ndarray  # peak core stress / yield


def wall_mechanics(
    material: LinerConfig, *, hot_wall: Any, cold_wall: Any, core_temperature: Any, coolant_temperature: Any,
    coolant_pressure: Any, gas_pressure: Any, inner_radius: Any, liner_thickness: Any, core_height: Any, outer_thickness: Any,
    core_modulus_inplane: Any, core_modulus_radial: Any, core_concentration: Any, support_span: Any,
) -> WallMechanics:
    """All fields per station. Core moduli are effective values (Pa) at the core temperature."""
    m, nu = material, material.poisson_ratio
    a, t0 = m.thermal_expansion, m.assembly_temperature
    t_liner = 0.5 * (np.asarray(hot_wall, float) + cold_wall)
    layers = (
        (m.youngs_modulus(t_liner) * liner_thickness / (1 - nu), t_liner),
        (np.asarray(core_modulus_inplane, float) * core_height / (1 - nu), np.asarray(core_temperature, float)),
        (m.youngs_modulus(coolant_temperature) * outer_thickness / (1 - nu), np.asarray(coolant_temperature, float)),
    )
    e = sum(k * a * (t - t0) for k, t in layers) / sum(k for k, _ in layers)
    strain = e - a * (np.asarray(hot_wall, float) - t0)

    modulus, sy = m.youngs_modulus(hot_wall), m.yield_strength(hot_wall)
    size = np.abs(strain)
    eq = size / (1 - nu)
    for _ in range(30):
        secant = np.minimum(1.0, sy / (modulus * np.maximum(eq, 1e-12)))
        eq = size / (1 - (0.5 - (0.5 - nu) * secant))

    # pressure: two rings tied by a radial spring k (Pa/m)
    r_i = np.asarray(inner_radius, float) + 0.5 * np.asarray(liner_thickness)
    r_o = np.asarray(inner_radius, float) + liner_thickness + core_height + 0.5 * np.asarray(outer_thickness)
    ki = m.youngs_modulus(t_liner) * liner_thickness / r_i**2
    ko = m.youngs_modulus(coolant_temperature) * outer_thickness / r_o**2
    k = np.asarray(core_modulus_radial, float) / core_height
    p_o, p_i = np.asarray(coolant_pressure, float), np.asarray(gas_pressure, float) - coolant_pressure
    det = (ki + k) * (ko + k) - k**2
    u_i = ((ko + k) * p_i + k * p_o) / det
    u_o = ((ki + k) * p_o + k * p_i) / det
    hoop_o = m.youngs_modulus(coolant_temperature) * u_o / r_o
    traction = k * (u_o - u_i)
    bending = np.abs(p_i) * np.asarray(support_span) ** 2 / (2 * np.asarray(liner_thickness) ** 2)
    return WallMechanics(
        strain_range=eq, cycles=m.lcf_cycles(eq), inplane_strain=strain, outer_hoop_stress=hoop_o,
        outer_hoop_ratio=hoop_o / m.yield_strength(coolant_temperature),
        liner_hoop_stress=m.youngs_modulus(t_liner) * u_i / r_i, liner_bending_stress=bending, core_traction=traction,
        core_stress_ratio=np.abs(traction) * core_concentration / m.yield_strength(core_temperature),
    )
