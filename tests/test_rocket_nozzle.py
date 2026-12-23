"""Task R1: CEA wrapper, sizing, contour and 1D nozzle flow."""

import math

import numpy as np
import pytest

from voxlat.rocket import load_rocket_config
from voxlat.rocket.combustion import R_UNIVERSAL, ExpansionPath
from voxlat.rocket.nozzle import NozzleFlow, area_ratio_perfect_gas, build_contour, rao_angles

INCH = 0.0254


# ---- contour (no CEA needed) -------------------------------------------------------------------
@pytest.fixture(scope="module")
def sp125():
    """Huzel & Huang, NASA SP-125, sample calculation 4-2 (A-1 stage), pp. 96-98."""
    rt = 12.45 * INCH
    return build_contour(rt, 15.75 * INCH, rt * math.sqrt(14.0), 21915 * INCH**3, half_angle_deg=20.0,
                         shoulder_ratio=0.05, angles_deg=(27.4, 9.8))


def test_textbook_bell(sp125):
    assert sp125.x_exit / INCH == pytest.approx(102.4, abs=0.1)
    assert sp125.breaks[5] / INCH == pytest.approx(2.19, abs=0.01)
    assert sp125.radius(sp125.breaks[5]) / INCH == pytest.approx(12.99, abs=0.01)
    assert sp125.exit_radius / INCH == pytest.approx(46.7, abs=0.15)


def test_textbook_chamber_length(sp125):
    # the book has a sharp cylinder-cone corner: 30.57 in injector to throat; our small fillet changes it slightly
    assert -sp125.x_injector / INCH == pytest.approx(30.57, rel=0.02)
    assert sp125.volume(sp125.x_injector, 0.0) == pytest.approx(21915 * INCH**3, rel=1e-5)


def test_angle_table_against_the_textbook():
    n, e = rao_angles(14.0)
    assert n == pytest.approx(27.4, abs=0.3) and e == pytest.approx(9.8, abs=0.3)
    with pytest.raises(ValueError, match="outside"):
        rao_angles(3.0)


def test_contour_is_c1(sp125):
    for b in sp125.breaks[1:-1]:
        x = np.array([b - 1e-9, b + 1e-9])
        assert np.ptp(sp125.radius(x)) < 1e-8
        assert np.ptp(sp125.slope(x)) < 1e-5
    x = np.linspace(sp125.x_injector, sp125.x_exit, 20001)
    numeric = np.gradient(sp125.radius(x), x)
    assert np.abs(numeric - sp125.slope(x))[2:-2].max() < 5e-3
    assert sp125.slope(sp125.x_exit) == pytest.approx(math.tan(math.radians(9.8)))
    assert sp125.radius(x).min() == pytest.approx(sp125.throat_radius)


def test_contour_errors(sp125):
    with pytest.raises(ValueError, match="outside"):
        sp125.radius(sp125.x_exit + 0.1)
    with pytest.raises(ValueError, match="overlap"):
        build_contour(0.02, 0.025, 0.05, 1e-3, half_angle_deg=45.0, shoulder_ratio=2.0)
    with pytest.raises(ValueError, match="exceeds the chamber volume"):
        build_contour(0.02, 0.06, 0.05, 1e-5)


# ---- 1D flow against the exact perfect-gas relation ----------------------------------------------
@pytest.mark.parametrize("gamma", [1.13, 1.4])
def test_flow_matches_the_exact_area_mach_relation(gamma):
    p0, t0, mw = 2.5e6, 3300.0, 0.0205
    p = p0 * np.geomspace(1.0, 1e-3, 5)
    path = ExpansionPath(p, t0 * (p / p0) ** ((gamma - 1) / gamma), np.full(5, gamma), np.full(5, mw))
    flow = NozzleFlow(path)
    crit = (2 / (gamma + 1)) ** (gamma / (gamma - 1))
    assert flow.throat_pressure / p0 == pytest.approx(crit, rel=1e-3)
    exact_flux = p0 * math.sqrt(gamma * mw / (R_UNIVERSAL * t0)) * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)))
    assert flow.throat_flux == pytest.approx(exact_flux, rel=1e-5)
    for mach in (0.05, 0.3, 0.8, 0.98, 1.02, 1.5, 2.5):
        got = flow.at_area_ratio(area_ratio_perfect_gas(mach, gamma), mach > 1)["mach"][0]
        assert got == pytest.approx(mach, rel=1e-3)


# ---- against CEA ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("rocketcea")
    from voxlat.rocket.nozzle import design_engine

    return design_engine(load_rocket_config())


def test_engine_size(engine):
    comb, size, _, _ = engine
    assert comb.performance.isp_sea_level == pytest.approx(276.13, abs=0.05)
    assert 2e3 * size.throat_radius == pytest.approx(42.11, abs=0.02)
    assert size.fuel_flow / size.mass_flow == pytest.approx(0.25)
    e = comb.cfg.engine
    thrust = comb.performance.cf_sea_level * e.nozzle_efficiency * e.chamber_pressure * size.throat_area
    assert thrust == pytest.approx(e.thrust_sea_level, rel=1e-9)


def test_states_are_consistent(engine):
    comb = engine[0]
    for st in ("chamber", "throat", "exit"):
        s = comb.state(st)
        assert s.density == pytest.approx(s.pressure * s.molar_mass / (R_UNIVERSAL * s.temperature), rel=2e-3)
        assert s.sound_speed == pytest.approx(math.sqrt(s.gamma * s.pressure / s.density), rel=2e-3)
        for t in (s.equilibrium, s.frozen):
            assert t.prandtl == pytest.approx(t.cp * t.viscosity / t.conductivity, rel=2e-3)
        assert s.frozen.cp < s.equilibrium.cp
    with pytest.raises(ValueError, match="station"):
        comb.state("injector")


def test_flow_matches_cea(engine):
    comb, _, _, flow = engine
    p, pc = comb.performance, comb.chamber_pressure
    assert flow.throat_flux == pytest.approx(pc / p.cstar, rel=2e-3)
    ex, th = comb.state("exit"), comb.state("throat")
    got = {k: v[0] for k, v in flow.at_area_ratio(p.expansion_ratio, True).items()}
    assert got["mach"] == pytest.approx(ex.mach, rel=5e-3)
    assert got["temperature"] == pytest.approx(ex.temperature, rel=5e-3)
    assert got["pressure"] == pytest.approx(ex.pressure, rel=1e-2)
    assert flow.throat_pressure == pytest.approx(th.pressure, rel=5e-3)
    assert flow.thrust_coefficient(p.expansion_ratio, pc) == pytest.approx(p.cf_vacuum, rel=3e-3)


def test_reference_contour(engine):
    _, size, contour, flow = engine
    assert contour.volume(contour.x_injector, 0.0) == pytest.approx(size.chamber_volume, rel=1e-5)
    f = flow.along(contour, contour.grid(300))
    assert np.all(np.diff(f["mach"]) > -1e-12)
    assert f["mach"][0] == pytest.approx(0.073, abs=0.004)
    assert f["mach"][np.argmin(f["radius"])] == pytest.approx(1.0, abs=5e-3)
