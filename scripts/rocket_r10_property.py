"""Task R10: how strong is the supercritical property correction in a lattice?

  python scripts/rocket_r10_property.py        # ~20 s, writes results/rocket_r10_property.json

The jacket model multiplies Nu by (rho_w/rho_b)^a (cp_avg/cp_b)^b with a, b fitted to smooth tubes (Task R3). For every conjugate run the
factor s on both exponents is found with which the planar model gives the hot-wall temperature of the CFD (s = 1: as in tubes, 0: none).
"""

import json
from dataclasses import fields, replace

import numpy as np
from scipy.optimize import brentq

from voxlat.rocket import conjugate
from voxlat.rocket.closures import GapCorrection, TurbulentClosure
from voxlat.rocket.lattice_jacket import JacketOptions
from voxlat.utils import results_dir


def wall(case, s):
    ex = tuple(s * e for e in JacketOptions().exponents)
    m = conjugate.planar_model(case, closure=TurbulentClosure.load(), gap=GapCorrection.load(), steps_per_cell=4, exponents=ex)
    return float(m["hot_wall"].mean())


rows = []
for path in sorted((results_dir() / "rocket_cfd").glob("r10_*.json")):
    d = json.loads(path.read_text(encoding="utf-8"))
    if not d.get("per_cell"):
        continue
    names = {f.name for f in fields(conjugate.SectorCase)}
    case = replace(conjugate.SectorCase(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["case"].items() if k in names}))
    cfd = float(np.mean([c["hot_wall_mean"] for c in d["per_cell"]]))
    t1, t0 = wall(case, 1.0), wall(case, 0.0)
    s = brentq(lambda v, c=case, t=cfd: wall(c, v) - t, 0.2, 1.3, xtol=1e-3) if t1 - t0 > 20 else None  # low heat: no information
    dp = d.get("pressure_loss") or {}
    rows.append({"run": path.stem, "cfd": cfd, "model": t1, "model_without_factor": t0, "scale": s, "pressure_ratio": dp["cfd"] / dp["model"] if dp else None})
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
(results_dir() / "rocket_r10_property.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
