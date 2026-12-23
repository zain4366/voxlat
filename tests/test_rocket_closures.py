import json

import numpy as np
import pytest

from voxlat.rocket import closures as c


def test_friction_follows_measured_level_and_decay():
    m = c.TurbulentClosure()
    re = np.array([2000.0, 7000.0])
    for w, name in ((0.0, "gyroid"), (1.0, "diamond")):
        ratio = m.friction(re, 0.45, w) / c.prusack2024_friction(re, name)
        assert np.all((ratio > 0.8) & (ratio < 1.15)), (name, ratio)
    assert np.all(np.diff(m.friction(np.geomspace(100, 3e5, 40), 0.4, 0.3)) < 0)
    # laminar branch is the Darcy-Forchheimer law of Task 8, untouched below the transition
    assert m.friction(500.0, 0.4, 0.0) > m.friction(1000.0, 0.4, 0.0) > 2.0


def test_nusselt_inside_the_published_spread():
    m = c.TurbulentClosure()
    for re in (5e3, 7e3):
        lo, hi = c.brambati2024_nusselt(re, 0.7), c.prusack2024_nusselt(re, 0.7)
        assert lo < m.nusselt(re, 0.7, 0.4, 0.0) < hi
    assert m.nusselt(1e4, 1.5, 0.4, 0.0) > m.nusselt(1e4, 0.7, 0.4, 0.0)


def test_surface_area_matches_geometry():
    from voxlat.geometry.tpms import TPMSParams, grid_shape, sample_level_set, specific_surface_area, threshold_from_table

    for w, rho in ((0.0, 0.4), (1.0, 0.3)):
        shape = grid_shape(TPMSParams(w=w, rho=rho), 48)
        a = specific_surface_area(sample_level_set(shape, w), threshold_from_table(w, rho, "network"), "network")
        assert c.surface_area(rho, w) == pytest.approx(float(a), rel=5e-3)


def test_cfd_file_is_used_and_multipliers_scale(tmp_path):
    f = tmp_path / "fit.json"
    f.write_text(json.dumps({"f": {"c": [0.0, 0, 0, 0], "n": [-0.2, 0]}, "Nu": {"c": [np.log(100.0), 0, 0, 0], "n": [0.7, 0], "m": 0.4}}))
    m = c.TurbulentClosure.load(f, nusselt_multiplier=2.0)
    assert m.source == "cfd"
    assert m.friction(1e4, 0.4, 0.5) == pytest.approx(1.0)
    assert m.nusselt(1e5, 2.0, 0.4, 0.5) == pytest.approx(200 * 10**0.7 * 2**0.4)
    assert c.TurbulentClosure.load(tmp_path / "missing.json").source == "interim"
    with pytest.raises(ValueError):
        c.TurbulentClosure(source="cfd")


def test_literature_rows():
    t = c.literature_table()
    assert len(t) == len(c.LITERATURE_TURBULENT)
    assert not t[t.access.str.contains("listing")].implemented.any()  # nothing unread is used
