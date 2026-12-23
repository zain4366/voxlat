"""OpenFOAM cases for the turbulent closures (Tasks R4 and R5): geometry, case files, result reading.

One periodic cell of the network lattice (R4) or a strip of ``n_across`` cells between two walls (R5). Everything is scaled by
the cell size: L = 1, mean pore velocity 1, viscosity d_h / Re. The flow runs along z, the walls of a strip are at x = 0 and
x = n_across. The mesh comes from ``periodic_mesh`` (exactly periodic, wall layers with y+ about 1 at the highest Reynolds number).

Flow: incompressible, k-omega SST with all-y+ wall treatment (laminar for the lowest Reynolds numbers), driven by a uniform
pressure gradient that keeps the mean velocity. Heat: ``cfd/periodicTheta``, fully developed constant-flux problem.

Definitions as in ``closures``: d_h = 4 porosity / a_sf (lattice area only), Re = U d_h / nu, f = 2 d_h (dp/dx) / U^2, Nu = h d_h / k.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq

from voxlat.geometry.tpms import level_set, threshold_from_table
from voxlat.rocket.periodic_mesh import HexMesh, build_mesh, layer_heights

__all__ = ["CellCase", "build_case_mesh", "fit_closure", "read_results", "result_table", "wall_layers", "write_case"]


@dataclass(frozen=True)
class CellCase:
    name: str
    w: float
    rho: float
    reynolds: tuple[float, ...] = (1.0, 100.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5)
    laminar_below: float = 500.0
    prandtl: tuple[float, ...] = (0.7, 1.5, 3.0)
    n_across: float = 0.0  # 0: bulk cell, otherwise strip height in cells
    phase: float = 0.0  # cut phase of a strip at the hot wall
    base: int = 40  # grid cells per L
    layer_share: float = 1.3  # thickness of the wall layers in grid cells
    growth: float = 1.3  # largest height ratio of neighbouring layers
    yplus: float = 1.0  # target of the first cell centre at the highest Reynolds number
    iterations: int = 1500
    average: int = 500  # last iterations used for the mean fields

    @property
    def size(self) -> tuple[float, float, float]:
        return (self.n_across or 1.0, 1.0, 1.0)


def wall_layers(case: CellCase, dh: float) -> np.ndarray:
    """Wall distances of the layer points. First cell from y+ with an assumed friction velocity of 0.15 (f about 0.2)."""
    t = case.layer_share / case.base
    y1 = min(2 * case.yplus * dh / max(case.reynolds) / 0.15, t / 4)
    n = int(np.ceil(np.log(1 + t * (case.growth - 1) / y1) / np.log(case.growth)))
    ratio = 1.0 if n * y1 >= t else brentq(lambda q: y1 * (q**n - 1) / (q - 1) - t, 1 + 1e-6, case.growth + 1e-6)
    h = layer_heights(y1, ratio, n)
    return h * t / h[-1]


def build_case_mesh(case: CellCase) -> HexMesh:
    from voxlat.rocket.closures import surface_area

    c = float(threshold_from_table(case.w, case.rho))
    dh = 4 * (1 - case.rho) / float(surface_area(case.rho, case.w))
    return build_mesh(lambda p: level_set(p[:, 0] + case.phase, p[:, 1], p[:, 2], case.w) - c,
                      n=case.base, layers=wall_layers(case, dh), height=case.n_across)


def pore_volume(case: CellCase, n: int = 100) -> dict[str, float]:
    """Volume of the pore space in the box and the share of it that is cut off from the main flow region by the walls."""
    from scipy import ndimage

    ax = [(np.arange(int(round(n * s))) + 0.5) / n for s in case.size]
    x, y, z = np.meshgrid(*ax, indexing="ij")
    fluid = level_set(x + case.phase, y, z, case.w) > float(threshold_from_table(case.w, case.rho))
    lab, _ = ndimage.label(np.tile(fluid, (1 if case.n_across else 2, 2, 2)))
    size = np.bincount(lab.ravel())[1:]
    return {"volume": float(fluid.sum() / n**3), "trapped": float(1 - size.max() / size.sum())}


def _foam(cls: str, obj: str, body: str) -> str:
    return f"FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n{body}\n"


_SCHEMES = """
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; grad(p) Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss limitedLinear 1;
    div(phi,omega) bounded Gauss limitedLinear 1;
    div(phi,T) Gauss linearUpwind grad(T);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.5; }
wallDist { method meshWave; }
"""
_SOLUTION = """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05; }
    "(U|k|omega)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-10; relTol 0.05; }
    T { solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol 0.01; maxIter 300; }
}
SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; pRefCell 0; pRefValue 0; }
relaxationFactors { fields { p 0.7; } equations { U 0.8; "(k|omega)" 0.6; } }
"""
_RUN = r"""#!/bin/bash
# usage: bash run.sh [processes]
set -e
cd "$(dirname "$0")"
NP=${1:-4}
MPI="mpirun --oversubscribe -np $NP"
foamDictionary system/decomposeParDict -entry numberOfSubdomains -set $NP > /dev/null
checkMesh > log.checkMesh 2>&1 || true
decomposePar -force > log.decompose 2>&1
start=0
while read -r re nu model omega; do
  end=$((start + ITER))
  foamDictionary constant/transportProperties -entry nu -set $nu > /dev/null
  foamDictionary constant/turbulenceProperties -entry simulationType -set $model > /dev/null
  foamDictionary system/controlDict -entry endTime -set $end > /dev/null
  foamDictionary system/controlDict -entry functions/mean/timeStart -set $((end - AVERAGE)) > /dev/null
  foamDictionary system/thetaDict -entry nu -set $nu > /dev/null
  $MPI simpleFoam -parallel < /dev/null > log.flow_$re 2>&1
  $MPI periodicTheta -parallel < /dev/null > log.theta_$re 2>&1 || echo "heat solver failed at Re $re"
  echo "Re $re done at $(date +%T)"
  start=$end
done < reynolds.txt
"""


def write_case(case: CellCase, folder: str | Path) -> dict[str, Any]:
    """Complete OpenFOAM case; run it with ``bash run.sh``. Returns (and stores) the geometry data."""
    from voxlat.rocket.closures import surface_area

    root = Path(folder)
    for sub in ("0", "constant", "system"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    def put(path: str, text: str) -> None:
        (root / path).write_text(text, encoding="utf-8", newline="\n")

    a_sf = float(surface_area(case.rho, case.w))
    dh = 4 * (1 - case.rho) / a_sf
    mesh = build_case_mesh(case)
    mesh.write(root)
    quality = mesh.quality()
    if quality["bad_pyramids"] or quality["min_volume"] <= 0:
        raise RuntimeError(f"invalid cells in the mesh of {case.name}: {quality}")
    pore = pore_volume(case)
    lost = 1 - quality["volume"] / (pore["volume"] * (1 - pore["trapped"]))
    if abs(lost) > 0.02:
        raise RuntimeError(f"the mesh of {case.name} misses {lost:.1%} of the pore volume; use a finer grid (base)")
    info = {"case": asdict(case), "a_sf": a_sf, "dh": dh, "pore": {**pore, "lost_by_mesh": lost}, "mesh": {**mesh.info, **quality}}
    put("case.json", json.dumps(info, indent=1))
    walls = [q["name"] for q in mesh.patches if q["type"] == "wall"]
    put("system/controlDict", _foam("dictionary", "controlDict", f"""
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {case.iterations}; deltaT 1;
writeControl timeStep; writeInterval {case.iterations}; purgeWrite 2; writeFormat binary; writePrecision 10; timeFormat general;
runTimeModifiable false;
functions
{{
    mean
    {{
        type fieldAverage; libs (fieldFunctionObjects); writeControl writeTime; restartOnRestart true; timeStart 0;
        fields
        (
            U {{ mean on; prime2Mean off; base time; }}
            phi {{ mean on; prime2Mean off; base time; }}
        );
    }}
}}"""))
    put("system/fvSchemes", _foam("dictionary", "fvSchemes", _SCHEMES))
    put("system/fvSolution", _foam("dictionary", "fvSolution", _SOLUTION))
    put("system/decomposeParDict", _foam("dictionary", "decomposeParDict", "numberOfSubdomains 4; method scotch;"))
    put("system/fvOptions", _foam("dictionary", "fvOptions", "drive { type meanVelocityForce; active yes; selectionMode all; fields (U); "
                                  "Ubar (0 0 1); relaxation 0.7; }"))
    put("system/thetaDict", _foam("dictionary", "thetaDict", f"nu 1; Prt 0.85; Pr ({' '.join(map(str, case.prandtl))}); iterations 1500; "
                                  f"heated ({' '.join(w for w in walls if w != 'cold')});"))
    put("constant/transportProperties", _foam("dictionary", "transportProperties", "transportModel Newtonian; nu 1;"))
    put("constant/turbulenceProperties", _foam("dictionary", "turbulenceProperties",
        "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }"))

    def field(name: str, dims: str, value: str, wall: str, kind: str = "volScalarField") -> None:
        put(f"0/{name}", _foam(kind, name, f"dimensions {dims};\ninternalField uniform {value};\nboundaryField\n{{\n"
            f'    "per_.*" {{ type cyclic; }}\n    "({"|".join(walls)})" {{ {wall} }}\n}}'))

    k0, om0 = 0.02, np.sqrt(0.02) / (0.09**0.25 * 0.07 * dh)
    field("U", "[0 1 -1 0 0 0 0]", "(0 0 1)", "type noSlip;", "volVectorField")
    field("p", "[0 2 -2 0 0 0 0]", "0", "type zeroGradient;")
    field("k", "[0 2 -2 0 0 0 0]", f"{k0}", "type kqRWallFunction; value uniform 0;")
    field("omega", "[0 0 -1 0 0 0 0]", f"{om0:.4f}", f"type omegaWallFunction; blending tanh; value uniform {om0:.4f};")
    field("nut", "[0 2 -1 0 0 0 0]", "0", "type nutUSpaldingWallFunction; value uniform 0;")
    field("T", "[0 0 0 1 0 0 0]", "0", "type fixedGradient; gradient uniform 0; value uniform 0;")
    put("reynolds.txt", "".join(f"{r:g} {dh / r:.8g} {'laminar' if r < case.laminar_below else 'RAS'} 0\n" for r in case.reynolds))
    put("run.sh", _RUN.replace("ITER", str(case.iterations)).replace("AVERAGE", str(case.average)))
    return info


def read_results(folder: str | Path) -> dict[str, Any]:
    """Friction factor and Nusselt numbers of every finished Reynolds number, with convergence and mesh data."""
    root = Path(folder)
    info = json.loads((root / "case.json").read_text(encoding="utf-8"))
    case, rows = info["case"], []
    mesh = (root / "log.checkMesh").read_text(errors="replace") if (root / "log.checkMesh").exists() else ""
    info["mesh_ok"] = "Mesh OK" in mesh
    for key, pat in (("max_non_orthogonality", r"non-orthogonality Max: ([\d.]+)"), ("max_skewness", r"Max skewness = ([\d.]+)")):
        m = re.search(pat, mesh)
        info[key] = float(m.group(1)) if m else None
    num = r"([-+\d.eE]+)"
    for re_ in case["reynolds"]:
        flow, heat = root / f"log.flow_{re_:g}", root / f"log.theta_{re_:g}"
        if not (flow.exists() and heat.exists()):
            continue
        g = np.array([float(v) for v in re.findall(r"pressure gradient = " + num, flow.read_text(errors="replace"))])
        text = heat.read_text(errors="replace")
        m = re.search(rf"RESULT volume {num} velocity {num} cells (\d+)", text)
        if not len(g) or not m:
            continue
        volume, speed, cells = float(m.group(1)), float(m.group(2)), int(m.group(3))
        box = float(np.prod([case["n_across"] or 1.0, 1.0, 1.0]))
        area = {n: float(a) for n, a in re.findall(rf"RESULT wall (\w+) area {num}", text)}
        nu = info["dh"] / re_
        dh = 4 * volume / area["lattice"]  # of the mesh
        last = g[-case["average"]:]
        half = len(last) // 2
        row = {"re_nominal": re_, "re": speed * dh / nu, "f": 2 * dh * float(last.mean()) / speed**2, "f_std": float(last.std() / abs(last.mean())),
               "f_drift": float(last[half:].mean() / last[:half].mean() - 1), "cells": cells, "porosity": volume / box, "dh": dh, "area": area,
               "yplus": {n: float(a) for n, a in re.findall(rf"RESULT wall (\w+) area \S+ yplus {num}", text)},
               "yplus_max": {n: float(a) for n, a in re.findall(rf"RESULT wall (\w+) area \S+ yplus \S+ yplusmax {num}", text)}, "nu": {}}
        m = re.search(r"RESULT slabs volume (.*) flux (.*)", text)
        if m and case["n_across"]:
            row["slabs"] = {k: [float(v) for v in g.split()] for k, g in zip(("volume", "flux"), m.groups(), strict=True)}
        for line in re.findall(r"RESULT theta (.*)", text):
            t = line.split()
            d = {t[i]: t[i + 1] for i in range(1, len(t) - 1, 2)}
            pr = float(d["Pr"])
            # unit kinematic flux: Nu = q dh / (alpha dT)
            row["nu"].setdefault(t[0], []).append({"pr": pr, "residual": float(d["residual"]), "iterations": int(d["iterations"]),
                "Nu": dh / (nu / pr * float(d[f"dT_{t[0]}"])), **{k: float(v) for k, v in d.items() if k.startswith("dT_")}})
        rows.append(row)
    return {**info, "results": rows}


# ---------------------------------------------------------------------------------------------------------------------- fits
def result_table(folder: str | Path, pattern: str = "r4_*.json") -> Any:
    """One row per case, Reynolds number and Prandtl number."""
    import pandas as pd

    rows = []
    for path in sorted(Path(folder).glob(pattern)):
        d = json.loads(path.read_text(encoding="utf-8"))
        for r in d["results"]:
            base = {"case": d["case"]["name"], "w": d["case"]["w"], "rho": d["case"]["rho"], "base": d["case"]["base"],
                    "laminar": r["re_nominal"] < d["case"]["laminar_below"], **{k: r[k] for k in ("re_nominal", "re", "f", "f_std", "f_drift",
                    "cells", "porosity", "dh")}, "dh_design": d["dh"], "yplus": r["yplus"].get("lattice")}
            rows += [{**base, "pr": n["pr"], "Nu": n["Nu"], "nu_residual": n["residual"]} for n in r["nu"].get("lattice", [])]
    return pd.DataFrame(rows)


def fit_closure(table: Any, re_min: float = 900.0) -> dict[str, Any]:
    """Least squares in logarithms for the form of ``TurbulentClosure`` (docstring of ``_power_law``), one row per case and Re for f.

    ``error`` holds the rms and largest relative error of the fit and of leave-one-geometry-out predictions."""
    t = table[(table.re >= re_min) & ~table.laminar]
    out: dict[str, Any] = {"re_range": [float(t.re.min()), float(t.re.max())], "pr_range": [float(t.pr.min()), float(t.pr.max())],
                           "rho_range": [float(t.rho.min()), float(t.rho.max())], "error": {}}

    def design(q: Any, heat: bool) -> np.ndarray:
        r, w, x = q.rho.to_numpy() - 0.4, q.w.to_numpy(), np.log(q.re.to_numpy() / 1e4)
        cols = [np.ones(len(q)), w, r, w * r, x, w * x]
        return np.column_stack([*cols, np.log(q.pr.to_numpy())] if heat else cols)

    for key, col, heat in (("f", "f", False), ("Nu", "Nu", True)):
        q = t if heat else t.drop_duplicates(["case", "re_nominal"])
        A, y = design(q, heat), np.log(q[col].to_numpy())
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        left = np.empty(len(q))
        geometry = list(zip(q.w, q.rho, strict=True))
        for g in set(geometry):
            m = np.array([v == g for v in geometry])
            left[m] = A[m] @ np.linalg.lstsq(A[~m], y[~m], rcond=None)[0]
        out[key] = {"c": c[:4].tolist(), "n": c[4:6].tolist(), **({"m": float(c[6])} if heat else {})}
        out["error"][key] = {n: {"rms": float(np.sqrt(np.mean((np.exp(p - y) - 1) ** 2))), "max": float(np.max(np.abs(np.exp(p - y) - 1)))}
                             for n, p in (("fit", A @ c), ("left_out", left))}
    return out
