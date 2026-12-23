"""Task R2: Bartz gas-side heat transfer."""

import dataclasses

import numpy as np
import pytest

from voxlat.rocket import load_rocket_config
from voxlat.rocket.hotgas import HotGas, adiabatic_wall_temperature, bartz_coefficient, bartz_sigma

INCH, LBM, BTU, RANKINE, PSI, FOOT = 0.0254, 0.45359237, 1055.056, 5.0 / 9.0, 6894.757, 0.3048
H_UNIT = BTU / (INCH**2 * RANKINE)  # Btu/(in^2 s degF) -> W/(m^2 K)


def test_textbook_example():
    """NASA SP-125, sample calculation 4-3 (A-1 stage, LOX/RP-1), pp. 102-104."""
    a1 = dict(throat_diameter=24.9 * INCH, curvature_radius=11.71 * INCH, chamber_pressure=1000 * PSI,
              cstar=5660 * FOOT, cp=0.485 * BTU / (LBM * RANKINE), viscosity=4.18e-6 * LBM / INCH, prandtl=0.816)
    assert bartz_coefficient(**a1, area_ratio=1.0) / H_UNIT == pytest.approx(0.0027, abs=5e-5)
    # chamber: contraction ratio 1.6, wall at 0.8 T_0, sigma read as 1.05 from the chart
    sigma = bartz_sigma(0.8, 1.0, 0.4, 1.222)
    assert sigma == pytest.approx(1.05, abs=0.02)
    assert bartz_coefficient(**a1, area_ratio=1.6, sigma=1.05) / H_UNIT == pytest.approx(0.00185, abs=3e-5)


def test_limits():
    assert bartz_sigma(1.0, 1.0, 0.0, 1.2) == pytest.approx(1.0)
    assert bartz_sigma(0.2, 1.0, 1.0, 1.2) > bartz_sigma(0.8, 1.0, 1.0, 1.2)  # colder wall, larger h
    assert adiabatic_wall_temperature(3000.0, 0.0, 1.2, 0.7) == 3000.0
    assert adiabatic_wall_temperature(3000.0, 2.0, 1.2, 1.0) == pytest.approx(3000.0)


@pytest.fixture(scope="module")
def gas():
    pytest.importorskip("rocketcea")
    return HotGas.from_config(load_rocket_config())


def test_peak_is_at_the_throat(gas):
    q = gas.heat_flux(700.0)
    i = int(np.argmax(q))
    r_t = gas.radius.min()
    assert abs(gas.x[i]) < 0.2 * r_t  # slightly upstream, because sigma and T_aw fall with Mach number
    assert gas.x[i] <= 0.0
    assert 20e6 < q[i] < 35e6
    assert q[0] < 0.2 * q[i]
    assert np.all(np.diff(gas.adiabatic_wall_temperature) <= 1e-9)


def test_pressure_scaling():
    """h_g ~ p_c^0.8 at a fixed chamber geometry; c* and the transport properties change little."""
    pytest.importorskip("rocketcea")
    from voxlat.rocket.combustion import Combustion

    cfg = load_rocket_config()
    h = []
    for pc in (2.0e6, 4.0e6):
        comb = Combustion(cfg, chamber_pressure=pc)
        t = comb.state("chamber").frozen
        h.append(bartz_coefficient(throat_diameter=0.042, curvature_radius=0.02, chamber_pressure=pc,
                                   cstar=comb.performance.cstar, cp=t.cp, viscosity=t.viscosity, prandtl=t.prandtl,
                                   area_ratio=1.0))
    assert np.log2(h[1] / h[0]) == pytest.approx(0.8, abs=0.02)


def test_switches(gas):
    hot = dataclasses.replace(gas, gas_emissivity=0.1)
    film = dataclasses.replace(gas, film_effectiveness=0.2, film_temperature=400.0)
    scaled = dataclasses.replace(gas, calibration=0.8)
    assert np.all(hot.heat_flux(700.0) > gas.heat_flux(700.0))
    assert np.all(film.heat_flux(700.0) < gas.heat_flux(700.0))
    np.testing.assert_allclose(scaled.heat_flux(700.0), 0.8 * gas.heat_flux(700.0))
    # wall temperature may be a profile
    assert gas.heat_flux(np.full_like(gas.x, 700.0)) == pytest.approx(gas.heat_flux(700.0))


def test_heat_load_converges(gas):
    fine = HotGas.from_config(load_rocket_config(), n=1200)
    assert gas.heat_load(700.0) == pytest.approx(fine.heat_load(700.0), rel=2e-3)
