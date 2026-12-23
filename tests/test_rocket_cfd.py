import json

import numpy as np
import pytest

from voxlat.rocket.cfd import CellCase, choose_offset, read_results, write_case


@pytest.mark.parametrize("strip", [0.0, 1.5])
def test_case_files_and_connected_fluid(tmp_path, strip):
    case = CellCase("t", w=1.0, rho=0.4, n_across=strip, reynolds=(1.0, 1e4))
    info = write_case(case, tmp_path)
    assert info["lost_fluid"] < 0.002
    stl = (tmp_path / "constant/triSurface/lattice.stl").read_bytes()
    assert len(stl) == 84 + 50 * info["triangles"]
    mesh = (tmp_path / "system/blockMeshDict").read_text()
    assert ("hot" in mesh) == bool(strip) and mesh.count("cyclicAMI") == (4 if strip else 6)
    rows = [r.split() for r in (tmp_path / "reynolds.txt").read_text().splitlines()]
    assert [r[2] for r in rows] == ["laminar", "RAS"] and float(rows[1][1]) == pytest.approx(info["dh"] / 1e4)


def test_seed_point_is_in_the_fluid():
    from voxlat.geometry.tpms import level_set, threshold_from_table

    case = CellCase("t", w=0.5, rho=0.55)
    p = choose_offset(case)
    s = np.array(p["seed"]) + p["offset"]
    assert float(level_set(*s, 0.5)) > float(threshold_from_table(0.5, 0.55))


def test_reading_results(tmp_path):
    case = CellCase("t", w=0.0, rho=0.5, reynolds=(1e3,), prandtl=(1.0,), average=2)
    info = write_case(case, tmp_path)
    nu = info["dh"] / 1e3
    (tmp_path / "log.flow_1000").write_text("Pressure gradient source: uncorrected Ubar = 1, pressure gradient = 3\npressure gradient = 2\npressure gradient = 2\n")
    area, dt = 2.0, 0.5
    (tmp_path / "log.theta_1000").write_text(
        f"RESULT volume 0.5 velocity 1 cells 10\nRESULT wall lattice area {area} yplus 1.5 yplusmax 3\n"
        f"RESULT theta lattice Pr 1 iterations 20 residual 1e-08 dT_lattice {dt}\n")
    r = json.loads(json.dumps(read_results(tmp_path)))["results"][0]
    dh = 4 * 0.5 / area
    assert r["f"] == pytest.approx(2 * dh * 2) and r["re"] == pytest.approx(dh / nu) and r["yplus"] == {"lattice": 1.5}
    assert r["nu"]["lattice"][0]["Nu"] == pytest.approx(dh / (nu * dt))
