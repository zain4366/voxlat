import json

import numpy as np
import pytest

from voxlat.rocket.cfd import CellCase, build_case_mesh, fit_closure, read_results, wall_layers, write_case


@pytest.mark.parametrize("strip", [0.0, 1.5])
def test_case_files(tmp_path, strip):
    case = CellCase("t", w=1.0, rho=0.4, n_across=strip, reynolds=(1.0, 1e4), base=30 if strip else 20, growth=1.6)
    info = write_case(case, tmp_path)
    assert info["mesh"]["volume"] == pytest.approx(0.6 * (strip or 1), rel=0.02)
    assert info["mesh"]["wall_area"]["lattice"] == pytest.approx(info["a_sf"] * (strip or 1), rel=0.02)
    text = (tmp_path / "constant/polyMesh/boundary").read_text()
    assert ("hot" in text) == ("cold" in text) == bool(strip) and ("per_x_0" in text) == (not strip)
    rows = [r.split() for r in (tmp_path / "reynolds.txt").read_text().splitlines()]
    assert [r[2] for r in rows] == ["laminar", "RAS"] and float(rows[1][1]) == pytest.approx(info["dh"] / 1e4)


@pytest.mark.parametrize(("w", "rho", "strip"), [(0.0, 0.4, 0.0), (0.5, 0.4, 0.0), (0.0, 0.4, 1.0)])
def test_mesh_is_valid_and_exactly_periodic(w, rho, strip):
    m = build_case_mesh(CellCase("t", w=w, rho=rho, n_across=strip, reynolds=(1e4,), base=24, growth=1.6))
    q, g, n = m.quality(), m.geometry(), len(m.neighbour)
    assert q["bad_pyramids"] == 0 and q["min_volume"] > 0 and q["max_non_orthogonality"] < 88
    # every cell is closed, internal faces in OpenFOAM order
    total = np.zeros((m.n_cells, 3))
    np.add.at(total, m.owner, g["area"])
    np.add.at(total, m.neighbour, -g["area"][:n])
    assert np.abs(total).max() < 1e-12
    assert (m.owner[:n] < m.neighbour).all() and (np.diff(m.owner[:n] * m.n_cells + m.neighbour) > 0).all()
    pairs = {p["name"]: p for p in m.patches if p["type"] == "cyclic"}
    assert pairs
    for p in pairs.values():
        o = pairs[p["partner"]]
        a, b = (m.points[m.faces[k["start"]:k["start"] + k["n"]]] for k in (p, o))
        np.testing.assert_allclose(a[:, [0, 3, 2, 1]] + p["shift"], b, atol=1e-12)
    assert sum(p["n"] for p in m.patches) + n == len(m.faces)
    # points of the lattice wall lie on the surface, first layer everywhere
    from voxlat.geometry.tpms import level_set, threshold_from_table

    wall = next(p for p in m.patches if p["name"] == "lattice")
    x = m.points[np.unique(m.faces[wall["start"]:wall["start"] + wall["n"]])]
    assert np.abs(level_set(*x.T, w) - float(threshold_from_table(w, rho))).max() < 5e-3


def test_mesh_that_loses_a_pocket_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="misses"):
        write_case(CellCase("t", w=1.0, rho=0.4, n_across=1.5, reynolds=(1e4,), base=20, growth=1.6), tmp_path)


def test_wall_layers():
    case = CellCase("t", w=0.0, rho=0.4, reynolds=(1e3, 1e5))
    h = wall_layers(case, 0.8)
    d = np.diff(h)
    assert h[0] == 0 and h[-1] == pytest.approx(case.layer_share / case.base)
    assert d[0] == pytest.approx(2 * 0.8 / 1e5 / 0.15, rel=1e-6) and (d[1:] / d[:-1]).max() < case.growth + 1e-4


def test_reading_results(tmp_path):
    case = CellCase("t", w=0.0, rho=0.5, reynolds=(1e3,), prandtl=(1.0,), average=2, base=16)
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


def test_fit_recovers_the_closure_form():
    import pandas as pd

    from voxlat.rocket.closures import TurbulentClosure

    truth = {"f": {"c": [0.1, -0.2, 1.5, 0.3], "n": [-0.15, 0.05]}, "Nu": {"c": [4.5, 0.2, 0.8, -0.1], "n": [0.7, 0.02], "m": 0.4}}
    law = TurbulentClosure(source="cfd", coefficients=truth)
    t = pd.DataFrame([{"case": f"{w}{r}", "w": w, "rho": r, "re": re, "re_nominal": re, "pr": pr, "laminar": False} for w in (0, 0.5, 1.0)
                      for r in (0.25, 0.4, 0.55) for re in (1e3, 1e4, 1e5) for pr in (0.7, 3.0)])
    t["f"], t["Nu"] = law.friction(t.re, t.rho, t.w), law.nusselt(t.re, t.pr, t.rho, t.w)
    c = fit_closure(t)
    for k in ("f", "Nu"):
        np.testing.assert_allclose(c[k]["c"] + c[k]["n"], truth[k]["c"] + truth[k]["n"], atol=1e-9)
        assert c["error"][k]["left_out"]["max"] < 1e-9
    assert c["Nu"]["m"] == pytest.approx(0.4)
