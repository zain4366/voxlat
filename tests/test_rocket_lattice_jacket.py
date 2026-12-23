import time

import numpy as np
import pytest

pytest.importorskip("CoolProp")
pytest.importorskip("cea")

from voxlat.rocket import load_rocket_config  # noqa: E402
from voxlat.rocket.closures import GapCorrection, TurbulentClosure  # noqa: E402
from voxlat.rocket.lattice_jacket import (  # noqa: E402
    ChannelDesign, ChannelJacket, JacketOptions, LatticeDesign, LatticeJacket, lattice_properties)
from voxlat.rocket.mechanics import wall_mechanics  # noqa: E402
from voxlat.rocket.regen1d import ChannelGeometry, solve_channels  # noqa: E402

CFG = load_rocket_config()


@pytest.fixture(scope="module")
def jacket():
    return LatticeJacket(CFG, closure=TurbulentClosure(), gap=GapCorrection())  # not the fits in models/: the hand calculation uses these


@pytest.fixture(scope="module")
def uniform(jacket):
    return jacket.evaluate(LatticeDesign())


def test_energy_balance_and_bounds(uniform):
    r = uniform
    assert r.converged and r.energy_error < 1e-5
    assert np.all(r.hot_wall_temperature > r.cold_wall_temperature)
    assert np.all(r.cold_wall_temperature > r.solid_temperature) and np.all(r.solid_temperature > r.coolant_temperature)
    assert np.all(np.diff(r.coolant_temperature) > 0) and np.all(np.diff(r.coolant_pressure) < 0)
    assert abs(r.x[np.argmax(r.heat_flux)]) < 5e-3  # throat


def test_hand_calculation_at_the_throat(jacket, uniform):
    """Uniform gyroid, rho 0.4, L = h = 2 mm: every step redone with plain numbers."""
    r, i, li = uniform, int(np.argmin(np.abs(uniform.x))), CFG.liner
    a_sf = 3.04 / 2e-3  # Task 1: gyroid a_sf L at rho 0.4
    dh = 4 * 0.6 / a_sf
    rt = jacket.radius[i]
    G = jacket.mass_flow / (2 * np.pi * (rt + li.thickness + 1e-3) * 2e-3 * 0.6)
    assert r.pore_mass_flux[i] == pytest.approx(G, rel=1e-6)
    b = jacket.fluid.wall(r.coolant_temperature[i], r.coolant_pressure[i])
    assert r.reynolds[i] == pytest.approx(G * dh / b["viscosity"], rel=0.01)
    k_lattice = 0.243 * li.conductivity  # Task 2: k_eff / k_s at rho 0.4
    hs = r.h_interstitial[i]
    m = np.sqrt(hs * a_sf / k_lattice)
    fin = k_lattice * m * np.tanh(m * 2e-3)
    mixing = 2e-3 / (3 * (0.1 * G * b["cp"] * dh + b["conductivity"]))
    low, high = (1 / (1 / (0.6 * h_wall + fin) + mixing) for h_wall in (0.8 * hs, hs))  # hotter liner surface: lower h
    assert low < r.conductance[i] < 1.02 * high
    # heat path in series
    q = r.conductance[i] * (r.cold_wall_temperature[i] - r.coolant_temperature[i]) * (rt + li.thickness) / rt
    assert q == pytest.approx(r.heat_flux[i], rel=1e-3)
    drop = r.heat_flux[i] * li.thickness / li.conductivity
    assert r.hot_wall_temperature[i] - r.cold_wall_temperature[i] == pytest.approx(drop, rel=0.03)


def test_channel_core_matches_task_r3_solver():
    """Channels expressed as a homogenized core against the independent channel solver."""
    j = ChannelJacket(CFG, options=JacketOptions(dispersion=1e9, entrance_loss=-1.0))  # static inlet pressure, as in R3
    width = 2 * np.pi * (j.radius + CFG.liner.thickness) / 100 - 0.6e-3

    r = j.evaluate(ChannelDesign(rib=0.6e-3, gap=1e-3, channels=100))
    g = ChannelGeometry(j.path, j.radius, width, 1e-3, 100, CFG.liner.thickness, CFG.liner.conductivity, 5e-6)
    c = CFG.coolant
    ref = solve_channels(g, j.fluid, mass_flow=j.mass_flow, inlet_temperature=c.inlet_temperature, inlet_pressure=c.inlet_pressure,
                         hot_flux=j.gas.heat_flux, entrance_offset=1e6)
    assert np.max(np.abs(ref.hot_wall_temperature - r.hot_wall_temperature)) < 6.0
    assert r.pressure_drop == pytest.approx(ref.pressure_drop, rel=0.01)
    assert r.heat_load == pytest.approx(ref.heat_load, rel=0.005)


def test_widening_channel_cannot_gain_total_pressure():
    """Without friction and entrance loss a widening channel recovers the velocity head and nothing more (Bernoulli).
    An acceleration term G^2/rho instead of the integral of rho v dv recovers it twice and gives a pressure gain."""
    design = ChannelDesign(rib=0.6e-3, gap=(0.6e-3, 0.6e-3, 1.5e-3, 3e-3, 3e-3), channels=80)
    r = ChannelJacket(CFG).evaluate(design)
    ideal = ChannelJacket(CFG, options=JacketOptions(entrance_loss=0.0)).evaluate(design)
    assert 0 < ideal.pressure_drop < r.pressure_drop
    assert r.coolant_pressure[0] < CFG.coolant.inlet_pressure  # the static pressure starts below the manifold pressure


def test_trends(jacket, uniform):
    dense = jacket.evaluate(LatticeDesign(rho=0.45))
    assert dense.max_hot_wall_temperature < uniform.max_hot_wall_temperature and dense.pressure_drop > uniform.pressure_drop
    more = jacket.evaluate(LatticeDesign(), mass_flow=1.2 * jacket.mass_flow)
    assert more.max_hot_wall_temperature < uniform.max_hot_wall_temperature and more.pressure_drop > uniform.pressure_drop
    # finer cells only at the throat: cheaper in pressure than fine cells everywhere
    fine = (0.003, 0.003, 0.0018, 0.003, 0.003)
    graded = jacket.evaluate(LatticeDesign(cell_size=fine, gap=fine))
    everywhere = jacket.evaluate(LatticeDesign(cell_size=0.0018, gap=0.0018))
    assert graded.pressure_drop < 0.6 * everywhere.pressure_drop


def test_excessive_pressure_drop_is_a_violation_not_an_error(jacket):
    r = jacket.evaluate(LatticeDesign(rho=0.55, cell_size=0.0015, gap=0.0015))
    assert r.constraints["outlet_pressure"] > 0 and not r.feasible


def test_speed(jacket):
    t = time.perf_counter()
    for w in (0.0, 0.5, 1.0):
        jacket.evaluate(LatticeDesign(w=w))
    assert (time.perf_counter() - t) / 3 < 1.0


def test_lattice_properties_against_tasks_2_and_3():
    p = lattice_properties([0.4, 0.5, 0.55], [0.0, 1.0, 0.0])
    assert p["k"] == pytest.approx([0.243, 0.333, 0.384], rel=0.03)
    assert np.all(p["Cnn"] > p["E"])


def _wall(**kw):
    base = dict(hot_wall=700.0, cold_wall=640.0, core_temperature=300.0, coolant_temperature=200.0, coolant_pressure=8e6,
                gas_pressure=2e6, inner_radius=0.021, liner_thickness=8e-4, core_height=2e-3, outer_thickness=1.5e-3,
                core_modulus_inplane=1e10, core_modulus_radial=1.5e10, core_concentration=5.0, support_span=1e-3)
    return wall_mechanics(CFG.liner, **{**base, **kw})


def test_mechanics_limits():
    # uniform temperature: free expansion, no strain
    free = _wall(hot_wall=500.0, cold_wall=500.0, core_temperature=500.0, coolant_temperature=500.0)
    assert abs(free.inplane_strain) < 1e-12
    # rigid cold jacket: fully constrained liner
    stiff = _wall(outer_thickness=10.0, coolant_temperature=CFG.liner.assembly_temperature)
    assert stiff.inplane_strain == pytest.approx(-CFG.liner.thermal_expansion * (700 - CFG.liner.assembly_temperature), rel=1e-2)
    assert 1.5 < stiff.strain_range / abs(stiff.inplane_strain) < 2.0
    # the ring forces balance the net pressure p_gas r
    r = _wall()
    ri, ro = 0.021 + 4e-4, 0.021 + 8e-4 + 2e-3 + 7.5e-4
    force = r.liner_hoop_stress * 8e-4 / ri + r.outer_hoop_stress * 1.5e-3 / ro
    assert force == pytest.approx(2e6, rel=1e-6)
    assert _wall(hot_wall=750.0).cycles < r.cycles


def test_fatigue_law_inverts():
    n = np.array([50.0, 1000.0])
    assert CFG.liner.lcf_cycles(CFG.liner.lcf_strain_range(n)) == pytest.approx(n)
