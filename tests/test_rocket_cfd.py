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


def test_pores_that_meet_across_the_periodic_sides_count_as_connected():
    from voxlat.rocket.cfd import pore_volume

    assert pore_volume(CellCase("t", w=0.5, rho=0.55, n_across=0.75), n=60)["trapped"] < 1e-3
    assert pore_volume(CellCase("t", w=1.0, rho=0.4, n_across=1.5), n=60)["trapped"] < 1e-3


def test_metal_and_coolant_share_their_faces():
    """Conjugate mesh (Task R10): lattice and plate next to the strip, two cells long."""
    from voxlat.geometry.tpms import level_set, threshold_from_table
    from voxlat.rocket.periodic_mesh import build_mesh, layer_heights

    c = float(threshold_from_table(0.0, 0.4))
    h = layer_heights(0.004, 1.6, 4)
    m = build_mesh(lambda p: level_set(p[:, 0], p[:, 1], p[:, 2], 0.0) - c, n=16, layers=h * 0.05 / h[-1], height=1.0, length=2, liner=np.linspace(0, 0.3, 4))
    q, g, n, nf = m.quality(), m.geometry(), len(m.neighbour), m.info["zones"]["fluid"]
    assert q["bad_pyramids"] == 0
    assert g["volume"][:nf].sum() == pytest.approx(1.2, rel=0.02) and g["volume"][nf:].sum() == pytest.approx(0.8 + 0.6, rel=0.02)
    total = np.zeros((m.n_cells, 3))
    np.add.at(total, m.owner, g["area"])
    np.add.at(total, m.neighbour, -g["area"][:n])
    assert np.abs(total).max() < 1e-12
    wet = (m.owner[:n] < nf) & (m.neighbour >= nf)
    from voxlat.rocket.closures import surface_area

    # wetted surface: lattice plus open part of the plate
    lattice = 2 * float(surface_area(0.4, 0.0))
    area = np.linalg.norm(g["area"][:n][wet], axis=1).sum()
    assert lattice < area < lattice + 2.0

    # the two regions of the conjugate case: closed cells, all faces used once, wetted patches that sample each other
    from voxlat.rocket.periodic_mesh import split_regions

    part = split_regions(m, 0.5)
    centre, face_area = {}, {}
    for name, p in part.items():
        h, k = p.geometry(), len(p.neighbour)
        total = np.zeros((p.n_cells, 3))
        np.add.at(total, p.owner, h["area"])
        np.add.at(total, p.neighbour, -h["area"][:k])
        assert np.abs(total).max() < 1e-12 and (h["volume"] > 0).all()
        assert p.patches[-1]["start"] + p.patches[-1]["n"] == len(p.faces)
        centre[name] = {q["name"]: h["face_centre"][q["start"]:q["start"] + q["n"]] for q in p.patches}
        face_area[name] = {q["name"]: h["area"][q["start"]:q["start"] + q["n"]] for q in p.patches}
    assert sum(p.geometry()["volume"].sum() for p in part.values()) == pytest.approx(g["volume"].sum() / 8)
    pairs = [q for q in part["fluid"].patches if q["type"] == "mappedWall"]
    assert pairs and {q["name"] for q in pairs} == {q["name"] for q in part["solid"].patches if q["type"] == "mappedWall"}
    for q in pairs:
        offset = np.array([float(v) for v in q["entry"].split("offset (")[1].split(")")[0].split()])
        assert centre["fluid"][q["name"]] + offset == pytest.approx(centre["solid"][q["name"]], abs=1e-12)
        assert face_area["fluid"][q["name"]] == pytest.approx(-face_area["solid"][q["name"]], abs=1e-12)
    assert face_area["fluid"]["inlet"][:, 2].sum() == pytest.approx(-face_area["fluid"]["outlet"][:, 2].sum())


def test_wall_layers():
    case = CellCase("t", w=0.0, rho=0.4, reynolds=(1e3, 1e5))
    h = wall_layers(case, 0.8)
    d = np.diff(h)
    assert h[0] == 0 and h[-1] == pytest.approx(case.layer_share / case.base)
    assert d[0] == pytest.approx(2 * 0.8 / 1e5 / 0.15, rel=1e-6) and (d[1:] / d[:-1]).max() < case.growth + 1e-4


def test_reading_results(tmp_path):
    case = CellCase("t", w=0.0, rho=0.5, reynolds=(1.0, 1e3), prandtl=(1.0,), iterations=100, average=20, base=16)
    info = write_case(case, tmp_path)
    rows = [r.split() for r in (tmp_path / "reynolds.txt").read_text().splitlines()]
    drive = float(rows[1][3])
    assert [r[4:] for r in rows] == [["100", "80"], ["200", "180"]]
    nu, area, dt, volume = info["dh"] / 1e3, 2.0, 0.5, 0.5
    for name, file, value in (("speed", "volFieldValue.dat", "(0 0 {u})"), ("force_lattice", "force.dat", "0 0 {f} 0 0 0 0 0 {f}")):
        folder = tmp_path / "postProcessing" / name / "100"
        folder.mkdir(parents=True)
        (folder / file).write_text("# Time value\n" + "".join(f"{t} " + value.format(u=2.0 if t < 180 else 0.9, f=drive * volume) + "\n" for t in range(110, 201, 10)))
    (tmp_path / "log.theta_1000").write_text(
        f"RESULT turbulence yes\nRESULT volume {volume} velocity 0.9 cells 10\nRESULT wall lattice area {area} yplus 1.5 yplusmax 3\n"
        f"RESULT theta lattice Pr 1 iterations 20 residual 1e-08 change 1e-06 dT_lattice {dt}\n")
    out = json.loads(json.dumps(read_results(tmp_path)))["results"]
    assert len(out) == 1  # the first Reynolds number has no output
    r, dh = out[0], 4 * volume / area
    assert r["f"] == pytest.approx(2 * dh * drive / 0.81, rel=1e-6) and r["re"] == pytest.approx(0.9 * dh / nu) and r["yplus"] == {"lattice": 1.5}
    assert r["force_balance"] == pytest.approx(1, rel=1e-6) and r["f_std"] == 0 and r["turbulent_diffusion"]
    assert r["nu"]["lattice"][0]["Nu"] == pytest.approx(dh / (nu * dt))


@pytest.mark.parametrize("solver", ["simple", "simplec", "pimple"])
def test_solver_settings_are_complete(tmp_path, solver):
    write_case(CellCase("t", w=0.0, rho=0.5, reynolds=(1e3,), solver=solver, base=16), tmp_path)
    text = "".join((tmp_path / f).read_text() for f in ("system/fvSolution", "system/fvSchemes", "run.sh", "system/controlDict"))
    for left in ("RELAX", "CONSISTENT", "DDT", "BOUNDED", "SOLVER"):
        assert left not in text
    assert ("pimpleFoam" in text) == (solver == "pimple") and ("bounded Gauss" in text) == (solver != "pimple")
    for f in tmp_path.glob("system/*"):
        body = f.read_text()
        assert body.count("{") == body.count("}") and body.count("(") == body.count(")"), f.name


def test_stages_of_the_run_list():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("rocket_cfd", Path(__file__).parents[1] / "scripts/rocket_cfd.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r4, r5 = mod.cases("r4"), mod.cases("r5")
    assert {(c.w, c.rho) for c in r4.values()} == {(w, r) for w in (0.0, 0.5, 1.0) for r in (0.25, 0.4, 0.55)}
    assert max(c.reynolds[-1] for c in r4.values()) == 3e5
    assert {c.n_across for c in r5.values()} == {0.0, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0} and len(r5) <= 256
    assert all(set(c.reynolds) == {3e3, 1e4, 3e4} for c in r5.values())


def test_job_list_of_the_other_runs():
    import importlib.util
    from pathlib import Path

    import yaml

    spec = importlib.util.spec_from_file_location("rocket_jobs", Path(__file__).parents[1] / "scripts/rocket_jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.jobs(yaml.safe_load(mod.CONFIG.read_text(encoding="utf-8")))
    out = mod.jobs({"jobs": [{"name": "a_{s}", "run": "x {s}", "over": {"s": [1, 2]}}, {"name": "b", "run": "y", "os": "windows-latest"}]})
    assert out == [{"name": "a_1", "run": "x 1", "os": "ubuntu-latest"}, {"name": "a_2", "run": "x 2", "os": "ubuntu-latest"},
                   {"name": "b", "run": "y", "os": "windows-latest"}]
    with pytest.raises(ValueError):
        mod.jobs({"jobs": [{"name": "a", "run": "x", "over": {"s": [1, 2]}}]})


def test_gap_table_and_fit(tmp_path):
    """Synthetic strips with known b / N, wall ratio and dispersion constant are recovered."""
    from voxlat.rocket.cfd import fit_gap, gap_table
    from voxlat.rocket.closures import GapCorrection

    truth = GapCorrection(friction=(-0.2, 0.05, 0.3, 0.02), nusselt=(0.1, 0.0, -0.2, 0.0), wall_ratio=0.8, dispersion=0.06)
    for w in (0.0, 1.0):
        for rho in (0.25, 0.4, 0.55):
            for n in (0.0, 0.75, 1.0, 2.0, 4.0):
                phi, dh, a_sf, box, results = 1 - rho, 0.7, 4 * (1 - rho) / 0.7, n or 1.0, []
                for re in (3e3, 1e4, 3e4):
                    nu, u = dh / re, 1.0
                    f, Nu = 1.5 * (re / 1e4) ** -0.1, 100 * (re / 1e4) ** 0.7
                    alpha = nu / 1.5
                    heat = {"lattice": [{"pr": 1.5, "Nu": Nu * (truth.factor("nusselt", n, re, rho, w) if n else 1.0), "dT_lattice": 2.0, "dT_hot": 0.5}]}
                    if n:
                        q = dh / (truth.wall_ratio * Nu * alpha) + phi * n / (3 * (truth.dispersion * u * dh + alpha))
                        heat["hot"] = [{"pr": 1.5, "dT_hot": q}]
                    results.append({"re_nominal": re, "velocity": u, "porosity": phi, "dh": dh, "f": f * (truth.factor("friction", n, re, rho, w) if n else 1.0),
                                    "f_drift": 0.0, "force_balance": 1.0, "cells": 1, "area": {"lattice": a_sf * box, "hot": phi}, "nu": heat})
                case = {"name": f"r5_{w}_{rho}_{n}", "w": w, "rho": rho, "n_across": n, "phase": 0.0}
                (tmp_path / f"r5_{w}_{rho}_{n}.json").write_text(json.dumps({"case": case, "dh": dh, "a_sf": a_sf, "results": results}, default=float))
    t = gap_table(tmp_path)
    assert len(t) == 2 * 3 * 4 * 3 and t.cross.eq(0.25).all()
    fit = fit_gap(t)
    assert fit["friction"] == pytest.approx(truth.friction, abs=1e-6) and fit["nusselt"] == pytest.approx(truth.nusselt, abs=1e-6)
    assert fit["wall_ratio"] == pytest.approx(0.8, rel=1e-3) and fit["dispersion"] == pytest.approx(0.06, rel=1e-3)
    (tmp_path / "gap.json").write_text(json.dumps(fit))
    assert GapCorrection.load(tmp_path / "gap.json").factor("friction", 2.0, 1e4, 0.4, 0.0) == pytest.approx(0.9)


def test_fit_recovers_the_closure_form():
    import pandas as pd

    from voxlat.rocket.closures import CONDUCTANCE_FILE, TurbulentClosure, pore_conductance
    from voxlat.utils.paths import models_dir

    if not (models_dir() / CONDUCTANCE_FILE).exists():
        pytest.skip("run scripts/rocket_r4_conductance.py first")
    assert pore_conductance(0.55, 0.5) < 0.95 * min(pore_conductance(0.55, 0.25), pore_conductance(0.55, 0.75))

    truth = {"f": {"c": [0.1, -0.2, 1.5, -5.0], "n": [-0.15, 0.05]}, "Nu": {"c": [4.5, 0.2, 0.8, -1.1], "n": [0.7, 0.02], "m": 0.4}}
    law = TurbulentClosure(source="cfd", coefficients=truth)
    t = pd.DataFrame([{"case": f"{w}{r}", "w": w, "rho": r, "re": re, "re_nominal": re, "pr": pr, "laminar": False} for w in (0, 0.5, 1.0)
                      for r in (0.25, 0.4, 0.55) for re in (1e3, 1e4, 1e5) for pr in (0.7, 3.0)])
    t["f"], t["Nu"] = law.friction(t.re, t.rho, t.w), law.nusselt(t.re, t.pr, t.rho, t.w)
    c = fit_closure(t)
    for k in ("f", "Nu"):
        np.testing.assert_allclose(c[k]["c"] + c[k]["n"], truth[k]["c"] + truth[k]["n"], atol=1e-9)
        assert c["error"][k]["left_out"]["max"] < 1e-9
    assert c["Nu"]["m"] == pytest.approx(0.4)
