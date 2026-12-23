"""OpenFOAM cases for the turbulent closures (Tasks R4 and R5): geometry, case files, result reading.

One periodic cell of the network lattice (R4) or a strip of ``n_across`` cells between two walls (R5). Everything is scaled by
the cell size: L = 1, mean pore velocity 1, viscosity d_h / Re. The flow runs along z, the walls of a strip are at x = 0 and
x = n_across. The mesh comes from ``periodic_mesh`` (exactly periodic, wall layers with y+ about 1 at the highest Reynolds number).

Flow: incompressible, k-omega SST with all-y+ wall treatment (laminar for the lowest Reynolds numbers), driven by a fixed uniform
pressure gradient; the mean velocity, about 1, is a result. (OpenFOAM's ``meanVelocityForce`` corrects the gradient twice per
iteration, the two values differed by 12 to 30 % and the flow never settled.) ``solver``: "simple" or "simplec" (steady) or
"pimple" (transient, for flows without a steady state). Heat: ``cfd/periodicTheta``, fully developed constant-flux problem.

Definitions as in ``closures``: d_h = 4 porosity / a_sf (lattice area only), Re = U d_h / nu, f = 2 d_h (dp/dx) / U^2, Nu = h d_h / k.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq

from voxlat.geometry.tpms import level_set, threshold_from_table
from voxlat.rocket.periodic_mesh import HexMesh, build_mesh, layer_heights

__all__ = ["CellCase", "build_case_mesh", "check_volume", "fit_closure", "fit_gap", "gap_table", "read_results", "read_slices", "result_table", "wall_layers", "write_case"]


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
    solver: str = "simple"
    iterations: float = 3000  # per Reynolds number; flow time in L / U for "pimple"
    average: float = 1000  # last part, used for the mean fields
    cautious: bool = False  # for meshes with very oblique cells: damped first-order start, smaller non-orthogonal correction
    slices: bool = False  # keep velocity and temperature in the plane y = 0.25 (figures)

    def __post_init__(self) -> None:
        if self.solver not in ("simple", "simplec", "pimple"):
            raise ValueError(f"unknown solver {self.solver!r}")

    @property
    def transient(self) -> bool:
        return self.solver == "pimple"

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


# grid changes tried in this order when the repair leaves invalid cells: more cells per L, factor on the layer thickness
MESH_VARIANTS = ((0, 1.0), (0, 0.75), (2, 1.0), (-2, 1.0), (2, 0.75), (4, 1.0), (4, 0.75), (6, 1.0))


def build_case_mesh(case: CellCase, verbose: bool = False) -> HexMesh:
    """First valid mesh among ``MESH_VARIANTS``; ``info["variant"]`` tells which."""
    from voxlat.rocket.closures import surface_area

    c = float(threshold_from_table(case.w, case.rho))
    dh = 4 * (1 - case.rho) / float(surface_area(case.rho, case.w))
    failed = []
    for more, share in MESH_VARIANTS:
        k = replace(case, base=case.base + more, layer_share=case.layer_share * share)
        mesh = build_mesh(lambda p: level_set(p[:, 0] + case.phase, p[:, 1], p[:, 2], case.w) - c,
                          n=k.base, layers=wall_layers(k, dh), height=case.n_across, verbose=verbose)
        q = mesh.quality()
        if not q["bad_pyramids"] and q["min_volume"] > 0:
            mesh.info["variant"] = [more, share]
            return mesh
        failed.append((k.base, share, q["bad_pyramids"]))
    raise RuntimeError(f"invalid cells in the mesh of {case.name}, tried (base, layers, bad cells): {failed}")


def check_volume(case: CellCase, mesh: HexMesh) -> dict[str, float]:
    """Pore space of the mesh against the level set; an error if the mesh misses a part that belongs to the flow region."""
    pore = pore_volume(case)
    lost = 1 - mesh.quality()["volume"] / (pore["volume"] * (1 - pore["trapped"]))
    if abs(lost) > 0.02:
        raise RuntimeError(f"the mesh of {case.name} misses {lost:.1%} of the pore volume; use a finer grid (base)")
    return {**pore, "lost_by_mesh": lost}


def pore_volume(case: CellCase, n: int = 100) -> dict[str, float]:
    """Volume of the pore space in the box and the share of it that is cut off from the main flow region (periodic sides joined)."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ax = [(np.arange(int(round(n * s))) + 0.5) / n for s in case.size]
    x, y, z = np.meshgrid(*ax, indexing="ij")
    fluid = level_set(x + case.phase, y, z, case.w) > float(threshold_from_table(case.w, case.rho))
    lab, count = ndimage.label(fluid)
    pairs = [np.stack([lab.take(0, axis=k).ravel(), lab.take(-1, axis=k).ravel()]) for k in ((1, 2) if case.n_across else (0, 1, 2))]
    a, b = np.concatenate(pairs, axis=1)
    m = (a > 0) & (b > 0)
    part = connected_components(coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(count + 1, count + 1)), directed=False)[1]
    size = np.bincount(part[lab[fluid]])
    return {"volume": float(fluid.sum() / n**3), "trapped": float(1 - size.max() / size.sum())}


def _guess_friction(re_: float) -> float:
    """Rough Darcy factor (trial runs of the gyroid); sets the pressure gradient, so that the mean velocity comes out near 1."""
    return 195 / re_ + 1.3 * (max(re_, 1e3) / 1e4) ** -0.08


def _foam(cls: str, obj: str, body: str) -> str:
    return f"FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n{body}\n"


_SCHEMES = """
ddtSchemes { default DDT; }
gradSchemes { default cellLimited Gauss linear 1; grad(p) Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) BOUNDED Gauss linearUpwind grad(U);
    div(phi,k) BOUNDED Gauss limitedLinear 1;
    div(phi,omega) BOUNDED Gauss limitedLinear 1;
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
    "p|pFinal" { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.02; }
    "(U|k|omega)|(U|k|omega)Final" { solver PBiCGStab; preconditioner DILU; tolerance 1e-10; relTol 0.02; }
    T { solver PBiCGStab; preconditioner DILU; tolerance 1e-13; relTol 0.001; maxIter 1000; }
}
SIMPLE { nNonOrthogonalCorrectors 1; consistent CONSISTENT; pRefCell 0; pRefValue 0; }
PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
RELAX
"""
_RELAX = {
    "simple": 'relaxationFactors { fields { p 0.3; } equations { U 0.7; "(k|omega)" 0.6; } }',
    "simplec": 'relaxationFactors { fields { p 1; } equations { U 0.8; "(k|omega)" 0.7; } }',
    "pimple": 'relaxationFactors { equations { ".*" 1; } }',
}
_RUN = r"""#!/bin/bash
# usage: bash run.sh [processes]
set -e
cd "$(dirname "$0")"
NP=${1:-4}
MPI="mpirun --oversubscribe -np $NP"
foamDictionary system/decomposeParDict -entry numberOfSubdomains -set $NP > /dev/null
checkMesh > log.checkMesh 2>&1 || true
decomposePar -force > log.decompose 2>&1
if [ -d start ]; then  # the result becomes the initial field at time 0
  mkdir -p final; cp system/{controlDict,fvSchemes,fvSolution} final/; cp start/* system/
  read -r re nu model force rest < reynolds.txt
  foamDictionary constant/transportProperties -entry nu -set $nu > /dev/null
  sed -i "s/(0 0 [^)]*)/(0 0 $force)/g" system/fvOptions
  $MPI SOLVER -parallel < /dev/null > log.start 2>&1
  for d in processor*; do rm -r $d/[1-9]*/uniform; cp $d/[1-9]*/* $d/0/; rm -r $d/[1-9]*; done
  rm -rf postProcessing; cp final/* system/
fi
while read -r re nu model force end mean; do
  foamDictionary constant/transportProperties -entry nu -set $nu > /dev/null
  foamDictionary constant/turbulenceProperties -entry simulationType -set $model > /dev/null
  foamDictionary system/controlDict -entry endTime -set $end > /dev/null
  foamDictionary system/controlDict -entry functions/mean/timeStart -set $mean > /dev/null
  foamDictionary system/thetaDict -entry nu -set $nu > /dev/null
  sed -i "s/(0 0 [^)]*)/(0 0 $force)/g" system/fvOptions
  $MPI SOLVER -parallel < /dev/null > log.flow_$re 2>&1
  $MPI periodicTheta -parallel < /dev/null > log.theta_$re 2>&1 || echo "heat solver failed at Re $re"
  for d in processor*/$end; do cp -n "$(dirname $d)"/0/{k,omega,nut} $d/; done  # a laminar run does not write them
  if ls slice_*.txt > /dev/null 2>&1; then cat slice_*.txt > cut_$re.txt; rm slice_*.txt; fi
  echo "Re $re done at $(date +%T)"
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
    info = {"case": asdict(case), "a_sf": a_sf, "dh": dh, "pore": check_volume(case, mesh), "mesh": {**mesh.info, **mesh.quality()}}
    put("case.json", json.dumps(info, indent=1))
    walls = [q["name"] for q in mesh.patches if q["type"] == "wall"]
    every = 20 if case.transient else 10
    put("system/controlDict", _foam("dictionary", "controlDict", f"""
application {'pimpleFoam' if case.transient else 'simpleFoam'}; startFrom latestTime; startTime 0; stopAt endTime; endTime {case.iterations};
deltaT {0.002 if case.transient else 1}; adjustTimeStep {'yes' if case.transient else 'no'}; maxCo 2; maxDeltaT 0.02;
writeControl {'adjustable' if case.transient else 'timeStep'}; writeInterval {case.iterations}; purgeWrite 2; writeFormat binary; writePrecision 10;
timeFormat general; timePrecision 10; runTimeModifiable false;
functions
{{
    mean
    {{
        type fieldAverage; libs (fieldFunctionObjects); writeControl writeTime; restartOnRestart true; timeStart 0;
        fields ( {' '.join(f"{q} {{ mean on; prime2Mean off; base time; }}" for q in ("U", "phi", "nut", "k"))} );
    }}
    speed
    {{
        type volFieldValue; libs (fieldFunctionObjects); fields (U); operation volAverage; regionType all; writeFields false; log false;
        executeControl timeStep; executeInterval {every}; writeControl timeStep; writeInterval {every};
    }}
    {' '.join(f"force_{q} {{ type forces; libs (forces); patches ({q}); rho rhoInf; rhoInf 1; CofR (0 0 0); log false; executeControl timeStep; executeInterval {every}; writeControl timeStep; writeInterval {every}; }}" for q in walls)}
}}"""))
    schemes = _SCHEMES.replace("DDT", "Euler" if case.transient else "steadyState").replace("BOUNDED ", "" if case.transient else "bounded ")
    put("system/fvSchemes", _foam("dictionary", "fvSchemes", schemes))
    put("system/fvSolution", _foam("dictionary", "fvSolution", _SOLUTION.replace("CONSISTENT", "yes" if case.solver == "simplec" else "no")
                                   .replace("RELAX", _RELAX[case.solver])))
    if case.cautious:
        if case.transient:
            raise ValueError("cautious is for the steady solver")
        (root / "start").mkdir(exist_ok=True)
        schemes = schemes.replace("corrected 0.5", "corrected 0.33")
        put("system/fvSchemes", _foam("dictionary", "fvSchemes", schemes))
        put("start/fvSchemes", _foam("dictionary", "fvSchemes", schemes.replace("linearUpwind grad(U)", "upwind").replace("limitedLinear 1", "upwind")
                                     .replace("corrected 0.33", "corrected 0")))
        put("start/fvSolution", _foam("dictionary", "fvSolution", _SOLUTION.replace("CONSISTENT", "no").replace(
            "RELAX", 'relaxationFactors { fields { p 0.1; } equations { U 0.3; "(k|omega)" 0.3; } }')))
        put("start/controlDict", _foam("dictionary", "controlDict", "application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 800; deltaT 1; "
            "writeControl timeStep; writeInterval 800; purgeWrite 1; writeFormat binary; writePrecision 10; timeFormat general; runTimeModifiable false;"))
    put("system/decomposeParDict", _foam("dictionary", "decomposeParDict", "numberOfSubdomains 4; method scotch;"))
    # both keywords: "sources" is the current name, "injectionRateSuSp" the older one
    put("system/fvOptions", _foam("dictionary", "fvOptions", "drive { type vectorSemiImplicitSource; active yes; selectionMode all; volumeMode specific; "
                                  "sources { U ((0 0 1) 0); } injectionRateSuSp { U ((0 0 1) 0); } }"))
    put("system/thetaDict", _foam("dictionary", "thetaDict", f"nu 1; Prt 0.85; Pr ({' '.join(map(str, case.prandtl))}); iterations 1500; "
                                  f"heated ({' '.join(w for w in walls if w != 'cold')}); slice {'yes' if case.slices else 'no'};"))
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
    rows = []
    for i, re_ in enumerate(case.reynolds):
        end = (i + 1) * case.iterations
        rows.append(f"{re_:g} {dh / re_:.8g} {'laminar' if re_ < case.laminar_below else 'RAS'} {_guess_friction(re_) / (2 * dh):.8g} {end:g} {end - case.average:g}\n")
    put("reynolds.txt", "".join(rows))
    put("run.sh", _RUN.replace("SOLVER", "pimpleFoam" if case.transient else "simpleFoam"))
    return info


def _history(root: Path, name: str, start: float) -> np.ndarray | None:
    """Table written by a function object in the run that began at time ``start`` (brackets of vectors removed)."""
    files = [p for d in (root / "postProcessing" / name).glob("*") if abs(float(d.name) - start) < 1e-6 * max(1.0, start) for p in sorted(d.glob("*.dat"))
             if p.name in ("volFieldValue.dat", "force.dat")]
    if not files:
        return None
    lines = [q.replace("(", " ").replace(")", " ").split() for q in files[0].read_text(errors="replace").splitlines() if q.strip() and not q.startswith("#")]
    return np.array([[float(v) for v in q] for q in lines]) if lines else None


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
    for i, re_ in enumerate(case["reynolds"]):
        heat = root / f"log.theta_{re_:g}"
        speed = _history(root, "speed", i * case["iterations"])
        if speed is None or not heat.exists():
            continue
        text = heat.read_text(errors="replace")
        m = re.search(rf"RESULT volume {num} velocity {num} cells (\d+)", text)
        if not m:
            continue
        volume, u, cells = float(m.group(1)), float(m.group(2)), int(m.group(3))  # u: time mean, used for the heat transfer too
        box = float(np.prod([case["n_across"] or 1.0, 1.0, 1.0]))
        area = {n: float(a) for n, a in re.findall(rf"RESULT wall (\w+) area {num}", text)}
        nu = info["dh"] / re_
        dh = 4 * volume / area["lattice"]  # of the mesh
        drive = _guess_friction(re_) / (2 * info["dh"])
        t, w = speed[:, 0], speed[:, 3]
        last = w[t > t[-1] - case["average"]]
        half = len(last) // 2
        force = {n: float(np.mean(q[q[:, 0] > t[-1] - case["average"], 3])) for n in area if (q := _history(root, f"force_{n}", i * case["iterations"])) is not None}
        row = {"re_nominal": re_, "re": u * dh / nu, "velocity": u, "f": 2 * dh * drive / u**2, "f_std": 2 * float(last.std() / last.mean()),
               "f_drift": -2 * float(last[half:].mean() / last[:half].mean() - 1), "force_balance": sum(force.values()) / (drive * volume), "force_share":
               {n: v / (drive * volume) for n, v in force.items()}, "cells": cells, "porosity": volume / box, "dh": dh, "area": area,
               "yplus": {n: float(a) for n, a in re.findall(rf"RESULT wall (\w+) area \S+ yplus {num}", text)},
               "yplus_max": {n: float(a) for n, a in re.findall(rf"RESULT wall (\w+) area \S+ yplus \S+ yplusmax {num}", text)},
               "turbulent_diffusion": "RESULT turbulence yes" in text, "nu": {},
               "history": [[round(float(a), 4), round(float(b), 5)] for a, b in zip(t[:: max(1, len(t) // 60)] - i * case["iterations"], w[:: max(1, len(t) // 60)], strict=True)]}
        m = re.search(r"RESULT slabs volume (.*) flux (.*)", text)
        if m and case["n_across"]:
            row["slabs"] = {k: [float(v) for v in g.split()] for k, g in zip(("volume", "flux"), m.groups(), strict=True)}
        for line in re.findall(r"RESULT theta (.*)", text):
            t_ = line.split()
            d = {t_[j]: t_[j + 1] for j in range(1, len(t_) - 1, 2)}
            pr = float(d["Pr"])
            # unit kinematic flux: Nu = q dh / (alpha dT)
            row["nu"].setdefault(t_[0], []).append({"pr": pr, "residual": float(d["residual"]), "change": float(d.get("change", "nan")), "iterations": int(d["iterations"]),
                "Nu": dh / (nu / pr * float(d[f"dT_{t_[0]}"])), **{k: float(v) for k, v in d.items() if k.startswith("dT_")}})
        rows.append(row)
    return {**info, "results": rows}


def read_slices(folder: str | Path) -> dict[str, np.ndarray]:
    """Cells cut by the plane y = 0.25, one table per Reynolds number: x, z, u_z, temperature above the bulk for every heated wall."""
    return {p.stem.removeprefix("cut_"): np.loadtxt(p, dtype=np.float32, ndmin=2) for p in sorted(Path(folder).glob("cut_*.txt"))}


# ---------------------------------------------------------------------------------------------------------------------- fits
def result_table(folder: str | Path, pattern: str = "r4_*.json") -> Any:
    """One row per case, Reynolds number and Prandtl number."""
    import pandas as pd

    rows = []
    for path in sorted(Path(folder).glob(pattern)):
        d = json.loads(path.read_text(encoding="utf-8"))
        for r in d["results"]:
            base = {"case": d["case"]["name"], "w": d["case"]["w"], "rho": d["case"]["rho"], "base": d["case"]["base"],
                    "laminar": r["re_nominal"] < d["case"]["laminar_below"], **{k: r[k] for k in ("re_nominal", "re", "f", "f_std", "f_drift", "force_balance",
                    "cells", "porosity", "dh")}, "dh_design": d["dh"], "yplus": r["yplus"].get("lattice")}
            rows += [{**base, "pr": n["pr"], "Nu": n["Nu"], "nu_residual": n["residual"]} for n in r["nu"].get("lattice", [])]
    return pd.DataFrame(rows)


def fit_closure(table: Any, re_min: float = 900.0) -> dict[str, Any]:
    """Least squares in logarithms for the form of ``TurbulentClosure`` (docstring of ``_power_law``), one row per case and Re for f.

    ``error`` holds the rms and largest relative error of the fit and of leave-one-geometry-out predictions.
    Runs whose flow rate still fluctuates by more than 30 % are left out (listed in ``unsettled``)."""
    from voxlat.rocket.closures import pore_conductance

    if "f_std" in table:
        restless = table.f_std > 0.3
        names = sorted({f"{c} Re {r:g}" for c, r in zip(table.case[restless], table.re_nominal[restless], strict=True)})
        table = table[~restless]
    else:
        names = []
    t = table[(table.re >= re_min) & ~table.laminar]
    out: dict[str, Any] = {"re_range": [float(t.re.min()), float(t.re.max())], "pr_range": [float(t.pr.min()), float(t.pr.max())],
                           "rho_range": [float(t.rho.min()), float(t.rho.max())], "unsettled": names, "error": {}}

    def design(q: Any, heat: bool) -> np.ndarray:
        r, w, x = q.rho.to_numpy() - 0.4, q.w.to_numpy(), np.log(q.re.to_numpy() / 1e4)
        cols = [np.ones(len(q)), w, r, np.log(pore_conductance(q.rho.to_numpy(), w) / 0.69), x, w * x]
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


def gap_table(folder: str | Path, pattern: str = "r5_*.json") -> Any:
    """Strips of Task R5 against the bulk cell on the same grid, one row per case, Reynolds and Prandtl number.

    ``f_ratio``, ``Nu_ratio``: what a homogenized model with the nominal porosity and d_h sees, at the same superficial velocity:
    pressure gradient, and lattice conductance per volume, over the bulk values. ``R_hot``: superheat of the bare wall for unit
    kinematic heat flux on it, times U; ``cross``: superheat of the bare wall over that of the lattice when only the lattice is heated."""
    import pandas as pd

    rows = []
    for path in sorted(Path(folder).glob(pattern)):
        d = json.loads(path.read_text(encoding="utf-8"))
        c, dh, phi = d["case"], d["dh"], 1 - d["case"]["rho"]
        box = c["n_across"] or 1.0
        for r in d["results"]:
            nu, u = dh / r["re_nominal"], r["velocity"] * r["porosity"] / phi  # nominal pore velocity
            drive = r["f"] * r["velocity"] ** 2 / (2 * r["dh"])
            base = {"case": c["name"], "w": c["w"], "rho": c["rho"], "n": c["n_across"], "phase": c["phase"], "re_nominal": r["re_nominal"], "re": u * dh / nu,
                    "f": 2 * dh * drive / u**2, "f_drift": r["f_drift"], "force_balance": r["force_balance"], "cells": r["cells"], "porosity": r["porosity"],
                    "u": u, "dh": dh, "nu": nu, "open_wall": r["area"].get("hot", np.nan)}
            hot = {q["pr"]: q for q in r["nu"].get("hot", [])}
            for q in r["nu"]["lattice"]:
                h = hot.get(q["pr"], {})
                rows.append({**base, "pr": q["pr"], "Nu": q["Nu"] * (dh / r["dh"]) * r["area"]["lattice"] / box / d["a_sf"], "nu_change": q.get("change", np.nan),
                             "R_hot": h.get("dT_hot", np.nan) * u, "cross": q.get("dT_hot", np.nan) / q["dT_lattice"]})
    t = pd.DataFrame(rows)
    bulk, out = t[t.n == 0], []
    for (w, rho, pr), g in t[t.n > 0].groupby(["w", "rho", "pr"]):
        b = bulk[(bulk.w == w) & (bulk.rho == rho) & (bulk.pr == pr)].sort_values("re")
        if len(b) < 2:
            continue
        x, xb = np.log(g.re.to_numpy()), np.log(b.re.to_numpy())

        def reference(col: str) -> np.ndarray:  # power law between and beyond the bulk points
            y, i = np.log(b[col].to_numpy()), np.clip(np.searchsorted(xb, x) - 1, 0, len(xb) - 2)  # noqa: B023
            return np.exp(y[i] + (y[i + 1] - y[i]) / (xb[i + 1] - xb[i]) * (x - xb[i]))  # noqa: B023

        out.append(g.assign(f_ratio=g.f / reference("f"), Nu_ratio=g.Nu / reference("Nu"), Nu_bulk=reference("Nu")))
    return pd.concat(out, ignore_index=True) if out else t.iloc[:0]


def fit_gap(table: Any) -> dict[str, Any]:
    """Coefficients of ``GapCorrection`` with errors of: no correction, that form, a Gaussian process on its residuals, and the
    form 1 + (b0 + b1 w + b2 r + b3 ln Re) / N planned at first.

    Fits use means over the cut phases, ``left_out`` leaves one geometry (w, rho) out. A correction that does not beat "none" there is
    dropped (coefficients 0). Unsettled runs are excluded: force balance off by 5 % or drift of the flow rate above 15 %."""
    from scipy.optimize import least_squares
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    from voxlat.rocket.closures import GapCorrection

    keys = ["w", "rho", "n", "re_nominal", "pr"]
    bad = ~np.isfinite(table.f_ratio) | ((table.force_balance - 1).abs() > 0.05) | (table.f_drift.abs() > 0.15)
    dropped = sorted({f"{c} Re {r:g}" for c, r in zip(table.case[bad], table.re_nominal[bad], strict=True)})
    table = table[~bad]
    cols = ["re", "f_ratio", "Nu_ratio", "R_hot", "Nu_bulk", "dh", "nu", "u", "open_wall"]
    mean = table.groupby(keys)[cols].mean().reset_index()
    spread = table.groupby(keys)[["f_ratio", "Nu_ratio"]].std().mean()
    out: dict[str, Any] = {"n_range": [float(mean.n.min()), float(mean.n.max())], "re_range": [float(mean.re.min()), float(mean.re.max())],
                           "phase_std": {k: float(v) for k, v in spread.items()}, "unsettled": dropped, "error": {}}
    rms = lambda e: float(np.sqrt(np.mean(np.asarray(e) ** 2)))  # noqa: E731
    for key, col in (("friction", "f_ratio"), ("nusselt", "Nu_ratio")):
        q = mean if key == "nusselt" else mean.drop_duplicates(keys[:-1])
        A, y = GapCorrection.features(q.n, q.rho, q.w), q[col].to_numpy() - 1
        planned = np.column_stack([np.ones(len(q)), q.w, q.rho - 0.4, np.log(q.re / 1e4)]) / q.n.to_numpy()[:, None]
        b = np.linalg.lstsq(A, y, rcond=None)[0]
        geometry = np.array([f"{a}_{c}" for a, c in zip(q.w, q.rho, strict=True)])
        Z = np.column_stack([q.w, q.rho / 0.3, 1 / q.n, np.log(q.re) / 2.3])
        left, gp, first = np.empty(len(q)), np.empty(len(q)), np.empty(len(q))
        for g in np.unique(geometry):
            m = geometry == g
            c = np.linalg.lstsq(A[~m], y[~m], rcond=None)[0]
            left[m] = A[m] @ c
            first[m] = planned[m] @ np.linalg.lstsq(planned[~m], y[~m], rcond=None)[0]
            res = y[~m] - A[~m] @ c
            model = GaussianProcessRegressor(ConstantKernel(res.var() + 1e-8) * RBF(np.ones(Z.shape[1])) + WhiteKernel(1e-4), normalize_y=False, random_state=0)
            gp[m] = left[m] + model.fit(Z[~m], res).predict(Z[m])
        kept = rms(left - y) < rms(y)
        out[key] = b.tolist() if kept else [0.0] * 4
        out["error"][key] = {"none": rms(y), "fit": rms(A @ b - y), "left_out": rms(left - y), "left_out_gp": rms(gp - y),
                             "left_out_planned_form": rms(first - y), "largest": float(np.abs((A @ b if kept else 0) - y).max()), "kept": bool(kept)}

    # bare wall: superheat = 1 / (ratio h_bulk) + open share * gap / (3 (C U d_h + alpha)), all times U
    q = mean.dropna(subset=["R_hot"])
    if len(q):
        alpha = q.nu / q.pr

        def superheat(p: np.ndarray) -> np.ndarray:
            return (q.u * (q.dh / (np.exp(p[0]) * q.Nu_bulk * alpha) + q.open_wall * q.n / (3 * (np.exp(p[1]) * q.u * q.dh + alpha)))).to_numpy()

        s = least_squares(lambda p: np.log(superheat(p) / q.R_hot.to_numpy()), [0.0, np.log(0.1)])
        out.update(wall_ratio=float(np.exp(s.x[0])), dispersion=float(np.exp(s.x[1])))
        out["error"]["wall"] = {"fit": rms(np.exp(s.fun) - 1), "assumed": rms(superheat(np.array([0.0, np.log(0.1)])) / q.R_hot.to_numpy() - 1)}
    return out
