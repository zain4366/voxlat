"""Task R10: how strong is the supercritical property correction in a lattice?

  python scripts/rocket_r10_property.py        # ~60 s, writes results/rocket_r10_property.json and figures/rocket_r10_wall.png

The jacket model multiplies Nu by (rho_w/rho_b)^a (cp_avg/cp_b)^b with a, b fitted to smooth tubes (Task R3). For every conjugate run the
factor s on both exponents is found with which the planar model gives the hot-wall temperature of the CFD (s = 1: as in tubes, 0: none).
"""

import json
from dataclasses import fields, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from voxlat.rocket import conjugate  # noqa: E402
from voxlat.rocket.closures import GapCorrection, TurbulentClosure  # noqa: E402
from voxlat.rocket.lattice_jacket import JacketOptions  # noqa: E402
from voxlat.utils import results_dir, save_figure  # noqa: E402


def march(case, s):
    ex = tuple(s * e for e in JacketOptions().exponents)
    return conjugate.planar_model(case, closure=TurbulentClosure.load(), gap=GapCorrection.load(), steps_per_cell=4, exponents=ex)


def wall(case, s):
    return float(march(case, s)["hot_wall"].mean())


rows, long = [], []
for path in sorted((results_dir() / "rocket_cfd").glob("r10_*.json")):
    d = json.loads(path.read_text(encoding="utf-8"))
    if not d.get("per_cell"):
        continue
    names = {f.name for f in fields(conjugate.SectorCase)}
    case = replace(conjugate.SectorCase(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["case"].items() if k in names}))
    if path.stem.startswith("r10_final_"):
        long.append((case, d["per_cell"]))
    cfd = float(np.mean([c["hot_wall_mean"] for c in d["per_cell"]]))
    t1, t0 = wall(case, 1.0), wall(case, 0.0)
    s = brentq(lambda v, c=case, t=cfd: wall(c, v) - t, 0.2, 1.3, xtol=1e-3) if t1 - t0 > 20 else None  # low heat: no information
    dp = d.get("pressure_loss") or {}
    rows.append({"run": path.stem, "cfd": cfd, "model": t1, "model_without_factor": t0, "scale": s, "pressure_ratio": dp["cfd"] / dp["model"] if dp else None})
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
(results_dir() / "rocket_r10_property.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

if long:  # wall along the six cells of the final design
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    scale = float(np.mean([r["scale"] for r in rows if r["scale"]]))
    for s, color, label in ((1.0, "#52514e", "model, property correction of tubes"), (scale, "#2a78d6", f"model, correction x {scale:.2f}")):
        m = march(long[0][0], s)
        ax.plot(m["z"] / long[0][0].cell_size, m["hot_wall"], color=color, lw=2, label=label)
    for (case, cells), marker in zip(long, "osD", strict=False):
        ax.plot([c["cell"] - 0.5 for c in cells], [c["hot_wall_mean"] for c in cells], marker, ms=8, color="#eb6834", mec="white", ls="", label=f"CFD, cut position {case.phase:g}")
    ax.set(xlabel="distance from the inlet of the sector (cells)", ylabel="mean hot-wall temperature (K)", title="Throat of the final lattice design")
    ax.grid(True, color="#d9d8d4", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    save_figure(fig, "rocket_r10_wall")
