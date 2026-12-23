"""Validation case of Task R3: Haemisch, Suslov & Oschwald 2019 (doi:10.2514/1.B37394).

Methane-cooled CuCrZr chamber segment (DLR P8) with four rectangular channel
geometries. Conditions are transcribed from the tables of the paper; hot-gas-side
wall temperatures were recovered from its vector figures by
``scripts/rocket_r0_digitize_haemisch.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd
import yaml

from voxlat.utils.paths import data_dir

__all__ = ["HaemischCase", "htd_threshold", "load_haemisch2019"]


def htd_threshold(inlet_pressure: float, perimeter_ratio: float) -> float:
    """Heat flux per mass flux q_w/G (J/kg) above which heat transfer deteriorates.

    Eq. (6) of Haemisch et al. 2019: 2.4 (43.2e-6 p_in + 31.4) U / L_HG, with p_in in Pa,
    U the channel circumference and L_HG the hot-gas-side width per channel. The authors
    state it is out of scope for aspect ratios of about 9 and above.
    """
    return 2.4 * (43.2e-6 * inlet_pressure + 31.4) * perimeter_ratio


@dataclass(frozen=True)
class HaemischCase:
    """One sector (channel geometry) at one test condition. SI units."""

    case: str
    sector: str
    height: float
    width: float
    channels: int  # in the 90 degree sector
    inner_diameter: float
    length: float
    hot_wall_thickness: float
    conductivity: float
    roughness: float
    chamber_pressure: float
    segment_mass_flow: float  # all four sectors
    heat_flux: float  # calorimetric mean, W/m^2
    inlet_pressure: float
    outlet_pressure: float
    inlet_temperature: float
    flux_ratio: float | None  # reported q_w/G (J/kg), sector Q1 only
    wall_temperature: pd.DataFrame  # x_plot, x_thermocouple (m), T (K)

    @property
    def aspect_ratio(self) -> float:
        return self.height / self.width

    @property
    def channel_area(self) -> float:
        return self.height * self.width

    @property
    def hydraulic_diameter(self) -> float:
        return 2.0 * self.height * self.width / (self.height + self.width)

    @property
    def hot_width(self) -> float:
        """L_HG: hot-gas-side circumference per channel."""
        return math.pi * self.inner_diameter / (4 * self.channels)

    @property
    def mass_flow(self) -> float:
        """Sector mass flow assuming an equal split over the four sectors."""
        return self.segment_mass_flow / 4.0

    @property
    def mass_flux(self) -> float:
        """G in one channel, equal split (kg/(m^2 s))."""
        return self.mass_flow / (self.channels * self.channel_area)

    @property
    def mass_flux_reported(self) -> float | None:
        """G implied by the reported q_w/G (Q1 only). 3-21 % above the equal split."""
        return None if self.flux_ratio is None else self.heat_flux / self.flux_ratio

    @property
    def htd_threshold(self) -> float:
        return htd_threshold(self.inlet_pressure, 2 * (self.height + self.width) / self.hot_width)


def load_haemisch2019() -> dict[tuple[str, str], HaemischCase]:
    """All (case, sector) pairs that have wall-temperature data, keyed ``("c1", "Q1")``."""
    folder = data_dir() / "validation"
    raw: dict[str, Any] = yaml.safe_load((folder / "haemisch2019_harcc.yaml").read_text(encoding="utf-8"))
    table = pd.read_csv(folder / "haemisch2019_wall_temperature.csv", comment="#")
    table = table[table["quantity"] == "T_hot_wall"]
    seg = raw["segment"]
    out = {}
    for (case, sector), g in table.groupby(["case", "sector"], sort=False):
        cond, geo = raw["cases"][case], raw["sectors"][sector]
        out[case, sector] = HaemischCase(
            case=case,
            sector=sector,
            height=geo["height"],
            width=geo["width"],
            channels=geo["channels"],
            inner_diameter=seg["inner_diameter"],
            length=seg["length"],
            hot_wall_thickness=raw["hot_wall_thickness"],
            conductivity=seg["liner_conductivity"],
            roughness=seg["sand_grain_roughness"],
            chamber_pressure=cond["chamber_pressure"],
            segment_mass_flow=cond["mass_flow"],
            heat_flux=cond["heat_flux"],
            inlet_pressure=cond["inlet_pressure"],
            outlet_pressure=cond["outlet_pressure"],
            inlet_temperature=cond["inlet_temperature"],
            flux_ratio=cond["flux_ratio_q1"] if sector == "Q1" else None,
            wall_temperature=g[["x_plot", "x_thermocouple", "T"]].reset_index(drop=True),
        )
    return out
