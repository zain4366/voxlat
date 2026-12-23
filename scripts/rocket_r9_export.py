"""Task R9: printable geometry of a rocket jacket design, with all checks.

  python scripts/rocket_r9_export.py checks results/rocket_designs/NAME.json     # numpy checks (parallel), about 3 minutes
  python scripts/rocket_r9_export.py build  results/rocket_designs/NAME.json --voxel 0.25 --sector 30     # PicoGK, STL
  python scripts/rocket_r9_export.py figure results/rocket_designs/NAME.json

Checks: thinnest wall and flow throat in windows at both ends, at the throat and at every section border (real space, fine
voxels); connection between the rings, trapped powder and loose pieces for the whole gap. Results: results/rocket_export/NAME_*.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from voxlat.export.rocket import RocketField, build_picogk, check_enclosed_voids, check_topology, check_window, sector_mask
from voxlat.utils import results_dir, save_figure

OUT = results_dir() / "rocket_export"


def window(field, s, voxel):  # the field comes from the parent: CEA (engine contour) cannot run in parallel
    return check_window(field, s, voxel=voxel)


def checks(a):
    f = RocketField.from_design(a.design)
    X, _, S = f.wall
    ends = [f.options.end_wall + 3.2 * float(f._tab(np.array([s]), f.L)[0][0]) for s in (0.0, f.length)]
    places = {"inlet end": f.length - ends[1], "injector end": ends[0], "throat": float(np.interp(0.0, X, S))}
    places |= {f"border {i + 1}": float(b) for i, b in enumerate(f.borders)}
    places |= {f"section {i + 1}": float(0.5 * (p + q)) for i, (p, q) in enumerate(zip([0.0, *f.borders], [*f.borders, f.length], strict=True))}
    t = time.time()
    r = Parallel(n_jobs=a.jobs)(delayed(window)(f, s, a.voxel) for s in places.values())
    topology = check_topology(f, a.step)
    out = {"design": Path(a.design).name, "geometry": f.describe(), "topology": topology, "enclosed_voids": check_enclosed_voids(f, a.void_step), "windows": dict(zip(places, r, strict=True)),
           "wall_ok": all(w["wall_ok"] for w in r), "pore_ok": all(w["pore_ok"] for w in r), "seconds": time.time() - t}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{Path(a.design).stem}_checks.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for k, w in out["windows"].items():
        print(f"{k:13s} s {w['s_mm']:6.1f} cell {w['cell_mm']:.2f} gap {w['gap_mm']:.2f} wall {w['min_wall_mm']:.3f} {'ok' if w['wall_ok'] else 'THIN'}"
              f"  throat {w['throat_mm']:.3f} {'ok' if w['pore_ok'] else 'NARROW'}  density {w['density']:.3f}")
    print("enclosed voids", out["enclosed_voids"])
    print({k: v for k, v in topology.items()}, f"{out['seconds']:.0f} s")


def build(a):
    f = RocketField.from_design(a.design)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{Path(a.design).stem}_{'full' if a.sector == 0 else f'sector{a.sector:g}'}"
    print(json.dumps(build_picogk(f, stem, voxel=a.voxel, sector_deg=a.sector, picogk_dir=os.environ.get("PICOGK_BIN")), indent=1))


def figure(a):
    import matplotlib.pyplot as plt

    f = RocketField.from_design(a.design)
    X, _, S = f.wall
    fig = plt.figure(figsize=(11, 7.4), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[1.0, 1.0])
    ax = top.subplots()
    step = 0.12
    x, y = np.arange(f.x_min - 1, f.x1 + 1, step), np.arange(0, f.r_max + 1, step)
    XX, YY = np.meshgrid(x, y, indexing="ij")
    ax.imshow((f.signed_distance(XX, YY, np.zeros_like(XX)) <= 0).T, origin="lower", extent=[x[0], x[-1], y[0], y[-1]], cmap="Greys", interpolation="nearest")
    ax.set(xlabel="axial position [mm], injector on the left", ylabel="radius [mm]")
    ax.set_title("Axial section through a coolant port", loc="left", fontsize=11)
    axes = low.subplots(1, 3, width_ratios=[1, 1, 1])
    cuts = [("Chamber", 0.5 * f.x0), ("Throat", 0.0), ("Nozzle", 0.7 * f.x1)]
    for q, (name, xc) in zip(axes, cuts, strict=True):
        m = sector_mask(f, 0.05, x_range=(xc, xc + 0.05), half_angle=math.radians(9))
        s = m.solid[0]
        rows = np.flatnonzero(s.any(axis=1))
        o = m.origin
        q.imshow(s[: rows[-1] + 1], origin="lower", extent=[o[2], o[2] + 0.05 * s.shape[1], o[1], o[1] + 0.05 * (rows[-1] + 1)], cmap="Greys", interpolation="nearest")
        q.set(xlabel="mm", title=f"{name}, x = {xc:.0f} mm")
    axes[0].set_ylabel("radius [mm]")
    save_figure(fig, f"rocket_r9_{a.name or Path(a.design).stem}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for fn in (checks, build, figure):
        q = sub.add_parser(fn.__name__)
        q.add_argument("design")
        q.set_defaults(fn=fn)
        q.add_argument("--voxel", type=float, default=0.07 if fn is checks else 0.25)
        q.add_argument("--sector", type=float, default=30.0)
        q.add_argument("--step", type=float, default=0.12)
        q.add_argument("--void-step", type=float, default=0.4)
        q.add_argument("--jobs", type=int, default=3)
        q.add_argument("--name", default="")
    a = p.parse_args()
    a.fn(a)
