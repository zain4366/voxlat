import numpy as np
import pytest

pytest.importorskip("CoolProp")
pytest.importorskip("rocketcea")

from voxlat.rocket import optimize as ro  # noqa: E402
from voxlat.rocket.lattice_jacket import ChannelDesign, LatticeDesign  # noqa: E402


@pytest.mark.parametrize("name", list(ro.FAMILIES))
def test_family_maps_the_unit_cube_to_the_bounds(name):
    f = ro.FAMILIES[name]
    lo, hi = f.design(np.zeros(f.n_var)), f.design(np.ones(f.n_var))
    assert isinstance(lo, ChannelDesign if f.kind == "channels" else LatticeDesign)
    for field, _ in f.blocks:
        a = "w" if field == "tpms" else field
        assert np.min(getattr(lo, a)) == pytest.approx(f.bounds(field)[0]) and np.max(getattr(hi, a)) == pytest.approx(f.bounds(field)[1])
    with pytest.raises(ValueError):
        f.design(np.zeros(f.n_var + 1))


def test_records_front_and_knee():
    p = ro.RocketProblem("c2_gyroid")
    t = p.evaluate([[0.5, 0.2, 0.2], [0.5, 0.3, 0.5], [0.0, 1.0, 1.0]], method="x")
    assert len(p.records) == 3 and list(t["eval"]) == [0, 1, 2]
    d = ro.evaluate_design(p.family.design([0.5, 0.2, 0.2]))
    assert t.max_hot_wall_temperature[0] == pytest.approx(d.max_hot_wall_temperature)
    assert not ro.feasible(t)[2]  # large cells and low density: too hot
    f = ro.front(t)
    assert set(f.index) <= {0, 1}
    assert ro.knee_index(np.array([[0, 1.0], [0.2, 0.2], [1.0, 0]])) == 1


def test_nsga2_and_parallel_evaluation_agree_and_improve():
    a = ro.run_nsga2(ro.RocketProblem("c2_gyroid"), pop_size=12, n_gen=3, seed=1)
    b = ro.run_nsga2(ro.RocketProblem("c2_gyroid", n_jobs=2), pop_size=12, n_gen=3, seed=1)
    np.testing.assert_allclose(a.table().max_hot_wall_temperature, b.table().max_hot_wall_temperature)
    assert ro.hypervolume_of(a.table()) >= ro.hypervolume_of(a.table()[:12]) > 0


def test_qnehvi_respects_the_budget():
    p = ro.run_qnehvi(ro.RocketProblem("c2_gyroid"), 18, n_init=12, q=3, seed=0, pool_size=64)
    t = p.table()
    assert len(t) == 18 and t.generation.max() == 2


def test_design_file_round_trip(tmp_path):
    x = [0.5, 0.2, 0.2]
    out = ro.save_design(tmp_path / "d.json", "c2_gyroid", x)
    assert out["design"]["w"] == 0.0 and len(out["fields"]["gap"]) == len(out["axial_position_m"])
