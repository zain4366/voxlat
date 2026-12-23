"""Task R3: property tables, Nusselt correlations, 1D channel model and its validation."""

import numpy as np
import pytest

pytest.importorskip("CoolProp")

from voxlat.rocket import load_haemisch2019, load_rocket_config  # noqa: E402
from voxlat.rocket.fluid import coolant  # noqa: E402
from voxlat.rocket.regen1d import (  # noqa: E402
    CORRELATIONS,
    ChannelGeometry,
    fin_efficiency,
    friction_factor,
    nusselt,
    solve_channels,
)


@pytest.fixture(scope="module")
def methane():
    return coolant()


def test_tables_match_coolprop(methane):
    from CoolProp.CoolProp import PropsSI

    rng = np.random.default_rng(1)
    p, t = rng.uniform(48e5, 134e5, 60), rng.uniform(110, 600, 60)

    def exact(name):
        return np.array([PropsSI(name, "T", a, "P", b, "Methane") for a, b in zip(t, p, strict=True)])

    bulk, wall = methane.bulk(exact("H"), p), methane.wall(t, p)
    for key, name in (("temperature", "T"), ("density", "D"), ("viscosity", "V"), ("conductivity", "L"), ("cp", "C")):
        np.testing.assert_allclose(bulk[key], exact(name), rtol=3e-3)
        np.testing.assert_allclose(wall[key], exact(name), rtol=1e-2)
    with pytest.raises(ValueError, match="pressure outside"):
        methane.wall(300.0, 30e5)


def test_friction_and_fins():
    assert friction_factor(1000.0) == pytest.approx(0.064)
    assert friction_factor(1e5) == pytest.approx(0.0180, rel=0.01)  # smooth pipe (Prandtl-Karman 0.01799)
    assert friction_factor(1e5, 0.01) == pytest.approx(0.0385, rel=0.02)  # Colebrook 0.0385
    assert fin_efficiency(1.0, 300.0, 1e-3, 1e-3) == pytest.approx(1.0, abs=1e-4)
    assert fin_efficiency(1e5, 300.0, 1e-3, 10e-3) < 0.13


def test_correlations_agree_far_from_the_critical_point(methane):
    """Gas-like methane with a small temperature difference: all correlations reduce to a pipe-flow Nu."""
    p = np.array([60e5])
    b, w = methane.wall(450.0, p), methane.wall(455.0, p)
    nu = {c: nusselt(c, b, w, methane.pseudocritical_temperature(p), re=np.array([2e5]))[0] for c in CORRELATIONS}
    assert nu["calibrated"] == pytest.approx(nu["gnielinski"], rel=0.02)
    assert nu["jackson"] == pytest.approx(nu["gnielinski"], rel=0.15)
    assert nu["bishop"] == pytest.approx(nu["gnielinski"], rel=0.25)
    with pytest.raises(ValueError, match="correlation"):
        nusselt("nope", b, w, 200.0, re=np.array([1e5]))


def _segment(k, n=61):
    return ChannelGeometry(np.linspace(0, k.length, n), k.inner_diameter / 2, k.width, k.height, k.channels,
                           k.hot_wall_thickness, k.conductivity, k.roughness, arc=0.25)


def _run(methane, key, n=61, **kw):
    k = load_haemisch2019()[key]
    r = solve_channels(_segment(k, n), methane, mass_flow=k.mass_flow, inlet_temperature=k.inlet_temperature,
                       inlet_pressure=k.inlet_pressure, hot_flux=lambda t: np.full_like(t, k.heat_flux), **kw)
    return k, r


def test_imposed_flux_energy_balance(methane):
    k, r = _run(methane, ("c1", "Q1"))
    exact = k.heat_flux * np.pi / 4 * k.inner_diameter * k.length
    assert r.converged and r.energy_error < 5e-3
    assert r.heat_load == pytest.approx(exact, rel=1e-6)
    assert k.mass_flow * (r.coolant_enthalpy[-1] - r.coolant_enthalpy[0]) == pytest.approx(exact, rel=1e-6)
    assert r.coolant_temperature[-1] == pytest.approx(276.0, abs=3.0)  # measured (Fig. 15)


def test_wall_balance_by_hand(methane):
    """Re-evaluate one station: conduction and convection carry the imposed flux."""
    k, r = _run(methane, ("b4", "Q1"))
    i, g = 30, _segment(k)
    fin = 2 * r.fin_efficiency[i] * k.height
    q = r.h_coolant[i] * (r.cold_wall_temperature[i] - r.coolant_temperature[i]) * (k.width + fin) / g.hot_width[i]
    assert q == pytest.approx(k.heat_flux, rel=1e-3)
    drop = r.hot_wall_temperature[i] - r.cold_wall_temperature[i]
    assert drop == pytest.approx(k.heat_flux * k.hot_wall_thickness / k.conductivity, rel=0.03)


def test_grid_convergence(methane):
    coarse, fine = (_run(methane, ("y2", "Q1"), n=n)[1] for n in (41, 161))
    assert coarse.hot_wall_temperature[-1] == pytest.approx(fine.hot_wall_temperature[-1], abs=0.5)
    assert coarse.pressure_drop == pytest.approx(fine.pressure_drop, rel=5e-3)


def test_validation_against_the_dlr_tests(methane):
    """48 hot-wall temperatures: about 50 K rms with the calibrated correction, about 190 K without it."""
    err = {"calibrated": [], "gnielinski": []}
    for key in load_haemisch2019():
        for corr, e in err.items():
            k, r = _run(methane, key, correlation=corr, tol=1e-4)
            t = k.wall_temperature
            e.append(np.interp(t["x_plot"], r.path, r.hot_wall_temperature) - t["T"].to_numpy())
    rms = {c: np.sqrt(np.mean(np.concatenate(e) ** 2)) for c, e in err.items()}
    assert rms["calibrated"] < 55.0
    assert rms["gnielinski"] > 150.0


def test_reference_engine_with_milled_channels(methane):
    pytest.importorskip("rocketcea")
    from voxlat.rocket.hotgas import HotGas
    from voxlat.rocket.nozzle import design_engine

    cfg = load_rocket_config()
    engine = design_engine(cfg)
    gas = HotGas.from_config(cfg, engine=engine, n=120)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(gas.x), np.diff(gas.radius)))])
    r = gas.radius[::-1]
    geo = ChannelGeometry((s[-1] - s)[::-1], r, 2 * np.pi * (r + cfg.liner.thickness) / 100 - 0.6e-3, 1.0e-3, 100,
                          cfg.liner.thickness, cfg.liner.conductivity, 6e-6)
    out = solve_channels(geo, methane, mass_flow=engine[1].fuel_flow, inlet_temperature=cfg.coolant.inlet_temperature,
                         inlet_pressure=cfg.coolant.inlet_pressure, hot_flux=lambda t: gas.heat_flux(t[::-1])[::-1])
    assert out.converged and out.energy_error < 5e-3
    assert 550 < out.hot_wall_temperature.max() < cfg.liner.max_hot_wall_temperature
    assert out.coolant_pressure.min() > cfg.coolant.min_outlet_pressure
    with pytest.raises(ValueError, match="rib"):
        ChannelGeometry((s[-1] - s)[::-1], r, 2e-3, 1e-3, 100, 8e-4, 320.0)
