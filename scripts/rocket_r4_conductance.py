"""Task R4: diffusive conductance of the pore space, the geometric quantity in the turbulent closures.

  python scripts/rocket_r4_conductance.py [--n 64]      # writes models/rocket_pore_conductance.json

D = effective diffusivity of the pores over (open diffusivity times porosity) = 1 / tortuosity, from the Laplace problem on the voxels of
one periodic cell. Gyroid, diamond and their blends are cubic, so one direction is enough (checked for one cell).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from voxlat.geometry.tpms import level_set, threshold_from_table
from voxlat.utils import run_record
from voxlat.utils.paths import models_dir


def conductance(point, n=64, axis=2):
    w, rho = point
    a = (np.arange(n) + 0.5) / n
    pore = (level_set(*np.meshgrid(a, a, a, indexing="ij"), w) > float(threshold_from_table(w, rho))).astype(float)
    link = [pore * np.roll(pore, -1, k) for k in range(3)]

    def operator(v):
        v = v.reshape(pore.shape)
        out = (1 - pore) * v
        for k in range(3):
            q = link[k] * (np.roll(v, -1, k) - v)
            out -= q - np.roll(q, 1, k)
        return out.ravel()

    s, failed = cg(LinearOperator((n**3, n**3), matvec=operator), (link[axis] - np.roll(link[axis], 1, axis)).ravel(), rtol=1e-6, maxiter=5000)
    if failed:
        raise RuntimeError(f"no convergence at {point}")
    s = s.reshape(pore.shape)
    return float((link[axis] * (np.roll(s, -1, axis) - s + 1)).mean() / pore.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=64)
    n = ap.parse_args().n
    w, rho = np.linspace(0, 1, 21), np.array([0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    with ProcessPoolExecutor() as pool:
        d = np.array(list(pool.map(partial(conductance, n=n), [(float(a), float(b)) for a in w for b in rho]))).reshape(len(w), len(rho))
    checks = {"other_direction": conductance((0.5, 0.55), n, 0) / conductance((0.5, 0.55), n, 2) - 1, "grid": conductance((0.5, 0.55), n) / conductance((0.5, 0.55), n // 2) - 1}
    print(np.array2string(d, precision=3), checks)
    out = {"w": w.tolist(), "rho": rho.tolist(), "D": d.round(5).tolist(), "n": n, "checks": checks, "run_record": run_record({"script": "rocket_r4_conductance"})}
    (models_dir() / "rocket_pore_conductance.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
