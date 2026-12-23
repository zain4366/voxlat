import json
import re
from pathlib import Path

import numpy as np
import pytest

from voxlat.export.picogk import _probe_exe
from voxlat.export.rocket import RocketExportOptions, RocketField, check_enclosed_voids, check_topology, probe_csharp, ring_radius, sector_mask


@pytest.fixture(scope="module")
def field():
    """Short hourglass wall: radius 24 mm at the ends, 18 mm at the throat."""
    x = np.linspace(-35, 35, 141)
    r = 21 - 3 * np.cos(2 * np.pi * x / 70)
    n = np.ones_like(x)
    f = {"rho": 0.4 * n, "w": 0.0 * n, "cell_size": 2.4 * n, "gap": 3.0 * n}
    return RocketField(x, r, f, RocketExportOptions(inlet_radius=4, outlet_radius=4))


def test_cells_around_follow_the_circumference(field):
    d = field.describe()
    assert all(n % 12 == 0 for n in d["cells_around"]) and len(set(d["cells_around"])) >= 2
    lo, hi = d["circumferential_stretch"]
    assert 0.8 < lo < 1 < hi < 1.25
    # periodic after 30 degrees
    p = np.random.default_rng(0).uniform([-30, 18, -0.2], [30, 28, 0.2], (2000, 3))
    a, b = (field.signed_distance(p[:, 0], p[:, 1] * np.cos(p[:, 2] + t), p[:, 1] * np.sin(p[:, 2] + t)) for t in (0.0, np.pi / 6))
    np.testing.assert_allclose(a[p[:, 1] < 25], b[p[:, 1] < 25], atol=1e-9)


def test_wall_coordinates(field):
    s, d = field.meridian(np.array([0.0, 0.0]), np.array([18.0, 19.5]))
    assert d == pytest.approx([0.0, 1.5], abs=0.02) and s == pytest.approx([field.length / 2] * 2, abs=0.05)


def test_gap_is_connected_and_has_the_design_density(field):
    r = check_topology(field, 0.2)
    assert r["connected"] and r["trapped_pockets"] == 0 and r["loose_pieces"] == 0
    assert abs(r["density_error_mean"]) < 0.02


def test_walls_are_solid_and_ports_open(field):
    y = field.wall[1][np.argmin(np.abs(field.wall[0]))]
    assert field.signed_distance(0.0, y + 0.4, 0.0) < 0 < field.signed_distance(0.0, y - 0.4, 0.0)  # liner, hot gas
    for g in field.rings:
        assert field.signed_distance(g["x"], g["r"] + 5, 0.0) > 0  # port on +y
    m = sector_mask(field, 0.5, half_angle=0.1)
    assert 0.1 < m.solid.mean() < 0.9


def test_no_powder_is_trapped_outside_the_gap(field, monkeypatch):
    assert check_enclosed_voids(field, 0.5)["count"] == 0
    # a bubble inside the flange must be found
    whole, xb, rb = field.signed_distance, field.x_min + 4.0, field.flange_r - 5.0

    def with_bubble(x, y, z, **kw):
        return np.maximum(whole(x, y, z, **kw), 1.5 - np.sqrt((x - xb) ** 2 + (y - rb * np.cos(0.5)) ** 2 + (z - rb * np.sin(0.5)) ** 2))

    monkeypatch.setattr(field, "signed_distance", with_bubble)
    v = check_enclosed_voids(field, 0.5)
    assert v["count"] == 1 and v["largest"][0]["mm3_per_quarter"] == pytest.approx(4 / 3 * np.pi * 1.5**3, rel=0.25)


def test_ring_radius():
    assert ring_radius(0.5, 22.0, 5e4) == pytest.approx(1e3 * np.sqrt(0.125 / (22 * np.sqrt(1e5 / 22)) / np.pi))


def test_csharp_reads_only_keys_that_python_writes(field, tmp_path):
    import voxlat.export

    doc = json.loads(field.write(tmp_path / "f").read_text(encoding="utf-8"))
    src = (Path(voxlat.export.__file__).parent / "dotnet/VoxLat.Export.Core/RocketField.cs").read_text(encoding="utf-8")
    ring = {k for g in doc["rings"] for k in g}
    options = set(re.findall(r'\b[oO](?:\.GetProperty)?\("([^"]+)"\)', src))
    ring_keys = set(re.findall(r'\bg\.GetProperty\("([^"]+)"\)', src))
    top = set(re.findall(r'\bj\.GetProperty\("([^"]+)"\)', src)) | set(re.findall(r'\bD\("([^"]+)"\)', src))
    assert options and ring_keys and top
    assert options <= set(doc["options"]) and ring_keys <= ring and top <= set(doc)


@pytest.mark.skipif(_probe_exe() is None, reason="VoxLat.Export.Probe is not built")
def test_csharp_matches_numpy(field, tmp_path):
    rng = np.random.default_rng(1)
    x, r, t = rng.uniform(field.x_min, field.x1, 20000), rng.uniform(16, field.r_max, 20000), rng.uniform(-np.pi, np.pi, 20000)
    p = np.column_stack([x, r * np.cos(t), r * np.sin(t)])
    np.testing.assert_allclose(probe_csharp(field.write(tmp_path / "f"), p), field.signed_distance(*p.T), atol=1e-9)
