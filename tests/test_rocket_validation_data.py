"""Task R0: consistency of the transcribed DLR validation case (Haemisch et al. 2019)."""

import math

import numpy as np
import pytest
import yaml

from voxlat.rocket import load_haemisch2019
from voxlat.utils import data_dir


@pytest.fixture(scope="module")
def cases():
    return load_haemisch2019()


@pytest.fixture(scope="module")
def raw():
    return yaml.safe_load((data_dir() / "validation" / "haemisch2019_harcc.yaml").read_text(encoding="utf-8"))


def test_all_cases_present(cases):
    assert len(cases) == 12  # nine conditions for Q1, plus Q2-Q4 at c1
    assert all(len(c.wall_temperature) == 4 for c in cases.values())


@pytest.mark.parametrize(
    "sector, area_mm2, dh_mm, ar",  # Table 2 of the paper
    [("Q1", 2.4, 1.5, 1.7), ("Q2", 2.24, 1.24, 3.5), ("Q3", 2.7, 0.58, 30.0), ("Q4", 2.3, 0.9, 9.2)],
)
def test_geometry_matches_derived_columns(cases, raw, sector, area_mm2, dh_mm, ar):
    c = cases["c1", sector]
    assert c.channel_area * 1e6 == pytest.approx(area_mm2, rel=1e-6)
    assert c.hydraulic_diameter * 1e3 == pytest.approx(dh_mm, abs=0.006)
    assert c.aspect_ratio == pytest.approx(ar, abs=0.05)
    # channel count x pitch fills the 90 degree sector at the channel bottom
    pitch = math.pi * (c.inner_diameter + 2 * c.hot_wall_thickness) / 4 / c.channels
    assert pitch == pytest.approx(c.width + raw["rib_width"], rel=0.02)


def test_deterioration_criterion_reproduces_the_reported_cases(cases, raw):
    """Eq. (6) with the transcribed pressures and geometry sorts all nine Q1 cases as in the text."""
    for (case, sector), c in cases.items():
        if sector == "Q1":
            assert (c.flux_ratio > c.htd_threshold) == (case in raw["deteriorated_q1"]), case


def test_wall_temperature_peaks(cases, raw):
    for (case, sector), c in cases.items():
        if sector != "Q1":
            continue
        T = c.wall_temperature["T"].to_numpy()
        assert (np.argmax(T) < 3) == (case in raw["deteriorated_q1"]), case
    assert np.all(np.diff(cases["c1", "Q3"].wall_temperature["T"]) > 0)  # aspect ratio 30: no peak


def test_mass_flux_discrepancy_is_known(cases):
    """The reported q_w/G implies 3-21 % more Q1 flow than an equal split (open issue for Task R3)."""
    r = [c.mass_flux_reported / c.mass_flux for (_, s), c in cases.items() if s == "Q1"]
    assert 1.02 < min(r) and max(r) < 1.22


def test_energy_balance_of_case_c1(cases, raw):
    """Q1: heat flux x area = m dh with the plotted outlet temperature (needs CoolProp)."""
    PropsSI = pytest.importorskip("CoolProp.CoolProp").PropsSI
    c = cases["c1", "Q1"]
    h = [PropsSI("H", "T", T, "P", p, "Methane") for T, p in
         ((c.inlet_temperature, c.inlet_pressure), (raw["outlet_temperature_c1"]["Q1"], c.outlet_pressure))]
    heat = c.heat_flux * math.pi * c.inner_diameter * c.length / 4
    assert c.mass_flow * (h[1] - h[0]) == pytest.approx(heat, rel=0.02)
