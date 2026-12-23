"""Task R0: reference engine config and loader."""

import dataclasses

import pytest

from voxlat.geometry import min_cell_size
from voxlat.rocket import load_rocket_config
from voxlat.rocket.config import METHANE_CRITICAL_PRESSURE
from voxlat.utils.config import ConfigError


@pytest.fixture(scope="module")
def cfg():
    return load_rocket_config()


def test_reference_values(cfg):
    assert cfg.engine.thrust_sea_level == 5000.0
    assert cfg.engine.chamber_pressure == 2.5e6
    assert cfg.engine.mixture_ratio == 3.0
    assert cfg.coolant.inlet_pressure == 8.0e6
    assert cfg.jacket.gap.lo == 0.0015 and cfg.jacket.gap.hi == 0.004
    assert cfg.cells_across_gap.lo == pytest.approx(0.5)
    assert cfg.cells_across_gap.hi == pytest.approx(8 / 3)


def test_frozen_and_serializable(cfg):
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.engine.mixture_ratio = 3.2
    assert cfg.to_dict()["liner"]["thickness"] == cfg.liner.thickness


def test_coolant_stays_supercritical(cfg):
    assert cfg.coolant.min_outlet_pressure > METHANE_CRITICAL_PRESSURE
    assert cfg.coolant.min_outlet_pressure > cfg.engine.chamber_pressure


def test_material_fits_match_the_handbook_equations(cfg):
    """Zhang et al. 2019, eqs. 1, 3, 5 evaluated by hand at 300 degC."""
    T = 300.0 + 273.15
    assert cfg.liner.youngs_modulus(T) == pytest.approx(101.23e9, rel=1e-3)
    assert cfg.liner.yield_strength(T) == pytest.approx(229.83e6, rel=1e-3)
    assert cfg.liner.ultimate_strength(T) == pytest.approx(285.56e6, rel=1e-3)


def test_lcf_curve(cfg):
    # eq. 7 at N_f = 1000: 2 * 3.5286 % * 1000^-0.26199 = 1.155 %
    assert cfg.liner.lcf_strain_range(1000) == pytest.approx(0.01155, rel=1e-3)
    assert cfg.liner.lcf_cycles(cfg.liner.lcf_strain_range(437.0)) == pytest.approx(437.0)


def test_smallest_cell_is_near_the_print_limit(cfg):
    """1.0 mm cells (plan draft) are not printable; 1.5 mm is, except diamond at the lowest density."""
    b = cfg.design_bounds
    for w in (0.0, 1.0):
        for rho in (b.relative_density.lo, 0.40, b.relative_density.hi):
            assert 1.0e-3 < min_cell_size(w, rho, cfg=cfg) < 1.03 * b.cell_size.lo


@pytest.mark.parametrize(
    "overrides",
    [
        {"engine": {"color": "red"}},
        {"engine": {"cstar_efficiency": 1.2}},
        {"chamber": {"contraction_ratio": 0.9}},
        {"nozzle": {"contour": "conical"}},
        {"coolant": {"min_outlet_pressure": 4.0e6}},  # below the critical pressure
        {"coolant": {"inlet_pressure": 4.9e6}},
        {"liner": {"thickness": 0.002}},
        {"liner": {"lcf_exponent": 0.2}},
        {"liner": {"yield_strength_fit": [1.0, 2.0]}},
        {"design_bounds": {"cell_size": [0.005, 0.006]}},
    ],
)
def test_bad_values_are_rejected(overrides):
    with pytest.raises(ConfigError):
        load_rocket_config(overrides=overrides)


def test_overrides_and_env(tmp_path, monkeypatch, cfg):
    c2 = load_rocket_config(overrides={"coolant": {"inlet_pressure": 1.0e7}})
    assert c2.coolant.inlet_pressure == 1.0e7
    assert c2.coolant.inlet_temperature == cfg.coolant.inlet_temperature
    monkeypatch.setenv("VOXLAT_ROCKET_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        load_rocket_config()


def test_mixture_ratio_is_the_cea_optimum(cfg):
    """O/F of the config maximizes the ideal equilibrium sea-level Isp (needs rocketcea)."""
    pytest.importorskip("rocketcea")
    from rocketcea.cea_obj import CEA_Obj

    c = CEA_Obj(oxName=cfg.engine.oxidizer, fuelName=cfg.engine.fuel)
    psia = 1.0 / 6894.757
    pc, pa = cfg.engine.chamber_pressure * psia, cfg.engine.ambient_pressure * psia

    def isp(mr):
        eps = c.get_eps_at_PcOvPe(Pc=pc, MR=mr, PcOvPe=cfg.engine.chamber_pressure / cfg.nozzle.exit_pressure)
        return c.estimate_Ambient_Isp(Pc=pc, MR=mr, eps=eps, Pamb=pa)[0]

    best = isp(cfg.engine.mixture_ratio)
    assert best > isp(cfg.engine.mixture_ratio - 0.2) and best > isp(cfg.engine.mixture_ratio + 0.2)
    assert best == pytest.approx(276.1, abs=0.5)
