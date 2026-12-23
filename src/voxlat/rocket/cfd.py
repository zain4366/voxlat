"""OpenFOAM cases for the turbulent closures (Tasks R4 and R5): geometry, case files, result reading.

One periodic cell of the network lattice (R4) or a strip of ``n_across`` cells between two walls (R5). Everything is scaled by
the cell size: L = 1, mean pore velocity 1, viscosity 1 / Re_L. The flow runs along z, the walls of a strip are at x = 0 and
x = n_across. The periodic faces are cyclicAMI pairs, because snappyHexMesh does not keep opposite faces identical.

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

from voxlat.geometry.tpms import level_set, threshold_from_table

__all__ = ["CellCase", "choose_offset", "read_results", "write_case", "write_surface"]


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
    base: int = 28  # background cells per L
    level: int = 1  # refinement level at the walls
    layers: int = 3
    iterations: int = 1500
    average: int = 500  # last iterations used for the mean fields

    @property
    def size(self) -> tuple[float, float, float]:
        return (self.n_across or 1.0, 1.0, 1.0)


def _phi(case: CellCase, x: Any, y: Any, z: Any, off: Any) -> np.ndarray:
    return level_set(np.asarray(x) + off[0], np.asarray(y) + off[1], np.asarray(z) + off[2], case.w) - float(
        threshold_from_table(case.w, case.rho))


def choose_offset(case: CellCase, n: int = 40) -> dict[str, Any]:
    """Shift of the lattice for which the fluid inside the box is one connected region (snappyHexMesh keeps only the region of the
    seed point), and that seed point: the fluid voxel farthest from the solid."""
    from scipy import ndimage

    ax = [(np.arange(int(round(n * s))) + 0.5) / n for s in case.size]
    g = np.meshgrid(*ax, indexing="ij")
    best: tuple[float, tuple[float, ...], tuple[float, ...]] | None = None
    shifts = np.arange(8) / 8
    for ox in ([case.phase] if case.n_across else shifts):
        for oy in shifts:
            for oz in shifts:
                fluid = _phi(case, *g, (ox, oy, oz)) > 0
                lab, k = ndimage.label(fluid)
                size = np.bincount(lab.ravel())[1:]
                lost = 1 - size.max() / fluid.sum()
                if best is None or lost < best[0] - 1e-12:
                    d = ndimage.distance_transform_edt(np.pad(lab == 1 + int(size.argmax()), 1))[1:-1, 1:-1, 1:-1]
                    q = np.unravel_index(int(d.argmax()), d.shape)
                    best = (float(lost), (float(ox), float(oy), float(oz)), tuple(float(a[i]) for a, i in zip(ax, q, strict=True)))
                if best[0] == 0:
                    break
            if best and best[0] == 0:
                break
        if best and best[0] == 0:
            break
    assert best is not None
    return {"lost_fluid": best[0], "offset": best[1], "seed": best[2]}


def write_surface(case: CellCase, offset: Any, path: str | Path, n: int = 96, margin: float = 0.1) -> int:
    """Lattice surface as binary STL, reaching beyond the box on all sides."""
    from skimage.measure import marching_cubes

    ax = [np.arange(-margin, s + margin + 0.5 / n, 1 / n) for s in case.size]
    v, f, _, _ = marching_cubes(_phi(case, *np.meshgrid(*ax, indexing="ij"), offset), 0.0, spacing=(1 / n,) * 3)
    v = v - margin
    t = v[f].astype("<f4")
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = normal, t
    with open(path, "wb") as fh:
        fh.write(b"lattice".ljust(80) + np.uint32(len(t)).tobytes() + rec.tobytes())
    return len(t)


def write_cut_lines(case: CellCase, offset: Any, path: str | Path, n: int = 192) -> int:
    """Lines where the lattice surface cuts the six box faces (OBJ). The mesher snaps to them, so that opposite faces get the
    same outline; without them the periodic faces overlap by only about 85 %."""
    from skimage.measure import find_contours

    size, verts, lines = case.size, [], []
    for a in range(3):
        b, c = (k for k in range(3) if k != a)
        u, v = (np.linspace(0, size[k], int(round(n * size[k])) + 1) for k in (b, c))
        for end in (0.0, size[a]):
            p: list[Any] = [None] * 3
            p[a], p[b], p[c] = end, u[:, None], v[None, :]
            for q in find_contours(np.broadcast_to(_phi(case, *p, offset), (len(u), len(v))).copy(), 0.0):
                q = q[:: 2] if np.allclose(q[-1], q[::2][-1]) else np.vstack([q[::2], q[-1:]])
                k = len(verts)
                for i, j in q:
                    w = [0.0] * 3
                    w[a], w[b], w[c] = end, i / n, j / n
                    verts.append(w)
                lines += [(k + i + 1, k + i + 2) for i in range(len(q) - 1)]
    text = "".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in verts) + "".join(f"l {i} {j}\n" for i, j in lines)
    Path(path).write_text(text, encoding="utf-8", newline="\n")
    return len(lines)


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
blockMesh > log.mesh
snappyHexMesh -overwrite >> log.mesh
checkMesh > log.checkMesh || true
decomposePar -force > log.decompose
start=0
while read -r re nu model omega; do
  end=$((start + ITER))
  foamDictionary constant/transportProperties -entry nu -set $nu > /dev/null
  foamDictionary constant/turbulenceProperties -entry simulationType -set $model > /dev/null
  foamDictionary system/controlDict -entry endTime -set $end > /dev/null
  foamDictionary system/controlDict -entry functions/mean/timeStart -set $((end - AVERAGE)) > /dev/null
  foamDictionary system/thetaDict -entry nu -set $nu > /dev/null
  $MPI simpleFoam -parallel < /dev/null > log.flow_$re
  $MPI periodicTheta -parallel < /dev/null > log.theta_$re
  echo "Re $re done at $(date +%T)"
  start=$end
done < reynolds.txt
"""


def write_case(case: CellCase, folder: str | Path) -> dict[str, Any]:
    """Complete OpenFOAM case; run it with ``bash run.sh``. Returns (and stores) the geometry data."""
    from voxlat.rocket.closures import surface_area

    root = Path(folder)
    for sub in ("0", "constant/triSurface", "system"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    def put(path: str, text: str) -> None:
        (root / path).write_text(text, encoding="utf-8", newline="\n")

    pos = choose_offset(case)
    tri = write_surface(case, pos["offset"], root / "constant/triSurface/lattice.stl")
    write_cut_lines(case, pos["offset"], root / "constant/triSurface/cuts.obj")
    a_sf = float(surface_area(case.rho, case.w))
    dh = 4 * (1 - case.rho) / a_sf
    info = {"case": asdict(case), **pos, "triangles": tri, "a_sf": a_sf, "dh": dh}
    put("case.json", json.dumps(info, indent=1))

    X, Y, Z = case.size
    nx, ny, nz = (max(4, round(case.base * s)) for s in case.size)
    verts = " ".join(f"({x} {y} {z})" for z in (0, Z) for x, y in ((0, 0), (X, 0), (X, Y), (0, Y)))
    faces = {"xm": "(0 4 7 3)", "xp": "(1 2 6 5)", "ym": "(0 1 5 4)", "yp": "(3 7 6 2)", "zm": "(0 3 2 1)", "zp": "(4 5 6 7)"}
    strip = case.n_across > 0
    walls = ["lattice"]
    patches = []
    for a, vec in (("x", (X, 0, 0)), ("y", (0, Y, 0)), ("z", (0, 0, Z))):
        if a == "x" and strip:
            patches += [f"hot {{ type wall; faces ({faces['xm']}); }}", f"cold {{ type wall; faces ({faces['xp']}); }}"]
            walls += ["hot", "cold"]
            continue
        for s, o, sign in (("m", "p", 1), ("p", "m", -1)):
            sep = " ".join(str(sign * c) for c in vec)
            patches.append(f"{a}{s} {{ type cyclicAMI; neighbourPatch {a}{o}; transform translational; separationVector ({sep}); lowWeightCorrection 0.2; "
                           f"faces ({faces[a + s]}); }}")
    put("system/blockMeshDict", _foam("dictionary", "blockMeshDict", f"scale 1;\nvertices ( {verts} );\nblocks ( hex (0 1 2 3 4 5 6 7) "
        f"({nx} {ny} {nz}) simpleGrading (1 1 1) );\nboundary\n(\n" + "\n".join(patches) + "\n);"))
    lv = case.level
    seed = " ".join(f"{v + 1.7e-4:.7f}" for v in pos["seed"])
    add = "true" if case.layers else "false"
    put("system/snappyHexMeshDict", _foam("dictionary", "snappyHexMeshDict", f"""
castellatedMesh true; snap true; addLayers {add};
geometry {{ lattice.stl {{ type triSurfaceMesh; name lattice; }} }}
castellatedMeshControls
{{
    maxLocalCells 4000000; maxGlobalCells 4000000; minRefinementCells 0; nCellsBetweenLevels 2; maxLoadUnbalance 0.1;
    features ( {{ file "cuts.obj"; level {lv}; }} ); refinementSurfaces {{ lattice {{ level ({lv} {lv}); patchInfo {{ type wall; }} }} }}
    refinementRegions {{}} resolveFeatureAngle 60; locationInMesh ({seed}); allowFreeStandingZoneFaces false;
}}
snapControls {{ nSmoothPatch 5; tolerance 2; nSolveIter 60; nRelaxIter 5; nFeatureSnapIter 15; explicitFeatureSnap true; implicitFeatureSnap false; multiRegionFeatureSnap false; }}
addLayersControls
{{
    relativeSizes true; layers {{ "({'|'.join(walls)})" {{ nSurfaceLayers {case.layers}; }} }}
    expansionRatio 1.4; finalLayerThickness 0.5; minThickness 0.05; nGrow 0; featureAngle 130; slipFeatureAngle 30; nRelaxIter 5;
    nSmoothSurfaceNormals 3; nSmoothNormals 3; nSmoothThickness 10; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.4;
    minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-15; minTetQuality 1e-15; minArea -1;
    minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
}}
mergeTolerance 1e-6;
"""))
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
            f'    "[xyz][mp]" {{ type cyclicAMI; }}\n    "({"|".join(walls)})" {{ {wall} }}\n}}'))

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
               "yplus": {n: float(a) for n, a in re.findall(rf"RESULT wall (\w+) area \S+ yplus {num}", text)}, "nu": {}}
        for line in re.findall(r"RESULT theta (.*)", text):
            t = line.split()
            d = {t[i]: t[i + 1] for i in range(1, len(t) - 1, 2)}
            pr = float(d["Pr"])
            # unit kinematic flux: Nu = q dh / (alpha dT)
            row["nu"].setdefault(t[0], []).append({"pr": pr, "residual": float(d["residual"]), "iterations": int(d["iterations"]),
                "Nu": dh / (nu / pr * float(d[f"dT_{t[0]}"])), **{k: float(v) for k, v in d.items() if k.startswith("dT_")}})
        rows.append(row)
    return {**info, "results": rows}
