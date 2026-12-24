"""Conjugate CFD of the jacket at the throat against the homogenized model (Task R10).

A flat sector of the jacket with the local design values: ``cells`` lattice cells along the flow, one across, the gap height
N L, the liner plate below, heated by the hot gas (coefficient and driving temperature of the 1D model at the throat). The coolant
enters with the local bulk state; its properties come from the CoolProp table at the local pressure. Solver:
chtMultiRegionSimpleFoam, k-omega SST with resolved walls. The mesh is that of ``periodic_mesh`` with ``liner``, cut open along z.

``planar_model`` marches the closures of the jacket model through the same flat sector, so both see the same conditions.
Left out in both: wall curvature, grading along the flow, the change of the gas-side coefficient along the sector.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voxlat.geometry.tpms import level_set, threshold_from_table
from voxlat.rocket.cfd import _SCHEMES, _SOLUTION, MESH_VARIANTS, CellCase, _foam, wall_layers
from voxlat.rocket.periodic_mesh import HexMesh, build_mesh, split_regions

__all__ = ["SectorCase", "planar_model", "read_sector", "sector_from_design", "sector_mesh", "write_sector"]

P_REF = 1e5  # Pa, outlet pressure in the solver; density depends on temperature only


@dataclass(frozen=True)
class SectorCase:
    """SI units. ``mass_flux`` is the pore mass flux of the 1D model (superficial value over 1 - rho)."""

    w: float
    rho: float
    cell_size: float
    gap: float
    liner_thickness: float
    conductivity: float
    pressure: float
    temperature: float  # coolant inlet, bulk
    mass_flux: float
    gas_coefficient: float
    gas_temperature: float
    cells: int = 6
    base: int = 32
    phase: float = 0.0
    iterations: int = 3000
    average: int = 1000
    yplus: float = 5.0  # target of the first cell centre; at 1 the flow diverges on the strips
    correction: float = 0.33  # limit of the non-orthogonal correction in the coupled run
    frozen: int = 100  # first iterations of the coupled run with the flow held (temperature only)
    start_relaxation: tuple[float, float, float, float] = (1.0, 0.3, 0.6, 0.5)  # rho, p_rgh, U, h; strong damping diverges
    fluid: str = "Methane"

    @property
    def n_across(self) -> float:
        return self.gap / self.cell_size

    @property
    def hydraulic_diameter(self) -> float:
        from voxlat.rocket.closures import surface_area

        return 4 * (1 - self.rho) / float(surface_area(self.rho, self.w)) * self.cell_size


def sector_from_design(path: str | Path, x: float = 0.0, **options: Any) -> SectorCase:
    """Local state of a stored lattice design at the axial position ``x`` (m, throat = 0), from the 1D jacket model."""
    from voxlat.rocket.lattice_jacket import LatticeJacket
    from voxlat.rocket.optimize import FAMILIES

    d = json.loads(Path(path).read_text(encoding="utf-8"))
    model = LatticeJacket()
    r = model.evaluate(FAMILIES[d["family"]].design(np.array(d["x_unit"])))
    i = int(np.abs(r.x - x).argmin())
    li = model.cfg.liner
    t_gas = float(model.gas.driving_temperature[i])
    q_hot = float(r.heat_flux[i])
    return SectorCase(
        w=float(r.fields["w"][i]), rho=float(r.fields["rho"][i]), cell_size=float(r.fields["cell_size"][i]), gap=float(r.fields["gap"][i]),
        liner_thickness=li.thickness, conductivity=li.conductivity, pressure=float(r.coolant_pressure[i]), temperature=float(r.coolant_temperature[i]),
        mass_flux=float(r.pore_mass_flux[i]), gas_coefficient=q_hot / (t_gas - float(r.hot_wall_temperature[i])), gas_temperature=t_gas,
        fluid=model.cfg.coolant.fluid, **options)


def planar_model(case: SectorCase, *, closure: Any = None, gap: Any = None, steps_per_cell: int = 8,
                 exponents: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    """Homogenized flat sector: same relations as ``LatticeJacket``, marched along the flow."""
    from scipy.optimize import brentq

    from voxlat.rocket.closures import GapCorrection, TurbulentClosure
    from voxlat.rocket.fluid import coolant
    from voxlat.rocket.lattice_jacket import JacketOptions, lattice_properties
    from voxlat.rocket.regen1d import property_factor

    closure, gap, ex = closure or TurbulentClosure.load(), gap or GapCorrection.load(), exponents or JacketOptions().exponents
    fluid, dh, phi, n = coolant(case.fluid), case.hydraulic_diameter, 1 - case.rho, case.n_across
    a_sf, k_solid = 4 * phi / dh, float(lattice_properties(case.rho, case.w)["k"]) * case.conductivity
    G, resist = case.mass_flux, case.liner_thickness / case.conductivity
    dz = case.cell_size / steps_per_cell
    h, p = float(fluid.enthalpy(case.temperature, case.pressure)), case.pressure
    rows = []
    for i in range(case.cells * steps_per_cell + 1):
        b = fluid.bulk(h, p)
        re = G * dh / b["viscosity"]
        f = float(closure.friction(re, case.rho, case.w) * gap.factor("friction", n, re, case.rho, case.w))
        nu = closure.nusselt(re, b["prandtl"], case.rho, case.w) * gap.factor("nusselt", n, re, case.rho, case.w)
        h0, tb = float(nu * b["conductivity"] / dh), float(b["temperature"])
        r_disp = case.gap / (3 * (gap.dispersion * G * b["cp"] * dh + b["conductivity"]))

        def flux(tw: float) -> float:
            h_w = gap.wall_ratio * h0 * property_factor(b, fluid.wall(tw, p), ex)  # noqa: B023
            mean = tb + 0.6 * (tw - tb)  # noqa: B023
            for _ in range(4):
                h_s = h0 * property_factor(b, fluid.wall(mean, p), ex)  # noqa: B023
                mh = np.sqrt(h_s * a_sf / k_solid) * case.gap
                eta = np.tanh(mh) / mh
                mean = tb + eta * (tw - tb)  # noqa: B023
            return float((tw - tb) / (1 / (phi * h_w + h_s * a_sf * case.gap * eta) + r_disp))  # noqa: B023

        tw = brentq(lambda v: flux(v) - case.gas_coefficient * (case.gas_temperature - v - flux(v) * resist), tb + 0.01, 1190.0)
        q = flux(tw)
        rows.append([i * dz, tw + q * resist, tw, q, tb, p, float(re), f])
        v_old = G / float(b["density"])
        h += q * dz / (G * phi * case.gap)
        dp = f * G**2 / (2 * float(b["density"]) * dh) * dz
        p -= dp + G * (G / float(fluid.bulk(h, p - dp)["density"]) - v_old)
    return dict(zip(("z", "hot_wall", "cold_wall", "heat_flux", "bulk", "pressure", "reynolds", "friction"), np.array(rows).T, strict=True))


def sector_mesh(case: SectorCase, *, verbose: bool = False) -> HexMesh:
    """Fluid, lattice and plate in units of the cell size; the first valid mesh among ``MESH_VARIANTS``."""
    from voxlat.rocket.fluid import coolant

    b = coolant(case.fluid).bulk(coolant(case.fluid).enthalpy(case.temperature, case.pressure), case.pressure)
    re = case.mass_flux * case.hydraulic_diameter / float(b["viscosity"])
    c = float(threshold_from_table(case.w, case.rho))
    plate = np.linspace(0, case.liner_thickness / case.cell_size, max(4, round(0.5 * case.base * case.liner_thickness / case.cell_size)))
    failed = []
    for more, share in MESH_VARIANTS:
        strip = CellCase("sector", w=case.w, rho=case.rho, reynolds=(re,), base=case.base + more, n_across=case.n_across, layer_share=1.3 * share, yplus=case.yplus)
        mesh = build_mesh(lambda p: level_set(p[:, 0] + case.phase, p[:, 1], p[:, 2], case.w) - c, n=strip.base,
                          layers=wall_layers(strip, case.hydraulic_diameter / case.cell_size), height=case.n_across, length=case.cells, liner=plate, verbose=verbose)
        bad = mesh.quality()["bad_pyramids"]
        if not bad:
            mesh.info["variant"] = [more, share]
            return mesh
        failed.append((strip.base, share, bad))
    raise RuntimeError(f"invalid cells in the sector mesh, tried (base, layers, bad cells): {failed}")


_RUN = r"""#!/bin/bash
# usage: bash run.sh [processes]
set -e
cd "$(dirname "$0")"
NP=${1:-4}
for r in fluid solid; do checkMesh -region $r > log.checkMesh_$r 2>&1 || true; done
# flow with constant properties on the fluid mesh first, in steps of the Reynolds number: a uniform start at the full one diverges
mkdir -p precursor/constant; cp -r constant/fluid/polyMesh precursor/constant/; sed -i 's/mappedWall/wall/' precursor/constant/polyMesh/boundary
decomposePar -force -case precursor > log.precursor_decompose 2>&1
: > log.precursor
while read -r nu end; do
  foamDictionary precursor/constant/transportProperties -entry nu -set $nu > /dev/null
  foamDictionary precursor/system/controlDict -entry endTime -set $end > /dev/null
  echo "=== nu $nu" >> log.precursor
  mpirun --oversubscribe -np $NP simpleFoam -parallel -case precursor < /dev/null >> log.precursor 2>&1
  fastest=$(grep "max(mag(U))" log.precursor | tail -n 1 | awk '{print $3}')
  if awk -v a=$fastest -v b=$(cat precursor/limit) 'BEGIN { exit !(a > b) }'; then echo "the start flow diverged at nu $nu: $fastest m/s"; exit 1; fi
done < precursor/viscosity
reconstructPar -latestTime -case precursor > log.precursor_reconstruct 2>&1
last=$(foamListTimes -case precursor -latestTime | tail -n 1)
bash take_field.sh precursor/$last/p 0/fluid/p_rgh $(cat precursor/density) PREF
for f in U k omega nut; do bash take_field.sh precursor/$last/$f 0/fluid/$f; done
decomposePar -allRegions -force > log.decompose 2>&1
# temperature with the flow held, first-order schemes, then the real settings
# one solver run; if the solver hangs: without new output for 5 minutes it is stopped and continued from the last fields
march() {
  for try in 1 2 3 4 5 6 7 8; do
    mpirun --oversubscribe -np $NP chtMultiRegionSimpleFoam -parallel < /dev/null >> $1 2>&1 &
    pid=$!; stalled=0
    while kill -0 $pid 2> /dev/null; do
      sleep 5
      if [ $(($(date +%s) - $(stat -c %Y $1))) -gt 300 ]; then stalled=1; echo "=== stalled, attempt $try" >> $1; kill -9 $pid; pkill -9 -f chtMultiRegionSimpleFoam || true; fi
    done
    if [ $stalled = 0 ]; then wait $pid; return; fi
    wait $pid || true
  done
  return 1
}
swap() { for f in controlDict fluid/fvSchemes fluid/fvSolution; do cp "$1/$f" "system/$f"; done; }
mkdir -p final/fluid; for f in controlDict fluid/fvSchemes fluid/fvSolution; do cp "system/$f" "final/$f"; done
: > log.start
for phase in frozen start; do
  [ -d $phase ] || continue
  echo "=== $phase" >> log.start
  swap $phase
  march log.start
done
swap final
: > log.flow
march log.flow
""".replace("PREF", f"{P_REF:g}")
_TAKE = r"""#!/bin/bash
# usage: bash take_field.sh SOURCE TARGET [factor offset]: cell values of SOURCE (ascii) into TARGET, which keeps its header and boundary
awk -v src="$1" -v a="${3:-1}" -v b="${4:-0}" -v scale="$#" '
  function copy(   on, inside) {  # line by line: collecting the field in a string takes hours for a million cells
    while ((getline line < src) > 0) {
      if (line ~ /^internalField/) on = 1
      if (!on) continue
      split(line, part, " ")
      if (part[1] == ")") inside = 0
      if (scale > 2 && inside) line = sprintf("%.10g", part[1] * a + b)
      if (part[1] == "(") inside = 1
      print line
      if (line ~ /;[ \t]*$/) return
    }
  }
  /^internalField/ { copy(); if ($0 !~ /;[ \t]*$/) skip = 1; next }
  skip { if (/;[ \t]*$/) skip = 0; next }
  { print }' "$2" > "$2.new" && mv "$2.new" "$2"
"""


def write_sector(case: SectorCase, folder: str | Path) -> dict[str, Any]:
    """Complete case; run it with ``bash run.sh``."""
    from voxlat.rocket.fluid import coolant

    root = Path(folder)

    def put(path: str, text: str) -> None:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8", newline="\n")

    def dictionary(path: str, body: str) -> None:
        put(path, _foam("dictionary", path.rsplit("/", 1)[-1], body))

    mesh = sector_mesh(case, verbose=True)
    quality = mesh.quality()
    parts = split_regions(mesh, case.cell_size)
    for name, m in parts.items():
        m.write(root, name)
    fluid = coolant(case.fluid)
    dh, phi = case.hydraulic_diameter, 1 - case.rho
    g = parts["fluid"].geometry()
    inlet = next(p for p in parts["fluid"].patches if p["name"] == "inlet")
    open_area = -float(g["area"][inlet["start"]:inlet["start"] + inlet["n"], 2].sum())
    flow = case.mass_flux * phi * case.gap * case.cell_size  # kg/s through the sector
    rho_in = float(fluid.wall(case.temperature, case.pressure)["density"])
    u_in = flow / (rho_in * open_area)
    model = planar_model(case)
    info = {"case": asdict(case), "dh": dh, "open_area": open_area, "mass_flow": flow, "inlet_velocity": u_in, "mesh": {**mesh.info, **quality},
            "cells": {n: m.n_cells for n, m in parts.items()}, "model": {k: v.tolist() for k, v in model.items()}}
    put("case.json", json.dumps(info, indent=1, default=float))

    # properties at the local pressure
    t = np.unique(np.concatenate([np.linspace(101, 180, 30), np.linspace(180, 300, 80), np.linspace(300, 1199, 60)]))
    q = fluid.wall(t, np.full_like(t, case.pressure))
    table = lambda key: "( " + " ".join(f"({a:.6g} {b:.8g})" for a, b in zip(t, q[key], strict=True)) + " )"  # noqa: E731
    dictionary("constant/fluid/thermophysicalProperties", f"""
thermoType {{ type heRhoThermo; mixture pureMixture; transport tabulated; thermo hTabulated; equationOfState icoTabulated; specie specie; energy sensibleEnthalpy; }}
mixture
{{
    specie {{ nMoles 1; molWeight 16.04; }}
    equationOfState {{ rho {table('density')}; }}
    thermodynamics {{ Hf 0; Sf 0; Cp {table('cp')}; }}
    transport {{ mu {table('viscosity')}; kappa {table('conductivity')}; }}
}}""")
    dictionary("constant/solid/thermophysicalProperties", f"""
thermoType {{ type heSolidThermo; mixture pureMixture; transport constIso; thermo hConst; equationOfState rhoConst; specie specie; energy sensibleEnthalpy; }}
mixture {{ specie {{ nMoles 1; molWeight 63.5; }} equationOfState {{ rho 8900; }} thermodynamics {{ Hf 0; Cp 390; }} transport {{ kappa {case.conductivity:.6g}; }} }}""")
    dictionary("constant/fluid/turbulenceProperties", "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }")
    for r in ("fluid", "solid"):
        dictionary(f"constant/{r}/radiationProperties", "radiation off; radiationModel none;")
    put("constant/regionProperties", _foam("dictionary", "regionProperties", "regions ( fluid (fluid) solid (solid) );"))
    put("constant/g", _foam("uniformDimensionedVectorField", "g", "dimensions [0 1 -2 0 0 0 0]; value (0 0 0);"))
    put("constant/fluid/g", _foam("uniformDimensionedVectorField", "g", "dimensions [0 1 -2 0 0 0 0]; value (0 0 0);"))

    planes = {"p_first": 0.5, "p_last": case.cells - 0.5}  # cells between: cells - 1
    dictionary("system/controlDict", f"""
application chtMultiRegionSimpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {case.iterations}; deltaT 1;
writeControl timeStep; writeInterval {min(250, case.iterations)}; purgeWrite 1; writeFormat binary; writePrecision 10; timeFormat general; runTimeModifiable false;
functions
{{
    mean_solid {{ type fieldAverage; libs (fieldFunctionObjects); region solid; writeControl writeTime; timeStart {case.iterations - case.average};
        fields ( T {{ mean on; prime2Mean off; base time; }} ); }}
    mean_fluid {{ type fieldAverage; libs (fieldFunctionObjects); region fluid; writeControl writeTime; timeStart {case.iterations - case.average};
        fields ( T {{ mean on; prime2Mean off; base time; }} U {{ mean on; prime2Mean off; base time; }} ); }}
    hot_side {{ type surfaces; libs (sampling); region solid; writeControl onEnd; surfaceFormat raw; fields (T TMean);
        surfaces {{ gas_side {{ type patch; patches (gas_side); interpolate false; }} lattice_end {{ type patch; patches (lattice_end); interpolate false; }} }} }}
    slice_fluid {{ type surfaces; libs (sampling); region fluid; writeControl onEnd; surfaceFormat raw; fields (TMean UMean);
        surfaces {{ mid {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point (0 {0.25 * case.cell_size:.8g} 0); normal (0 1 0); }} interpolate false; }} }} }}
    slice_solid {{ type surfaces; libs (sampling); region solid; writeControl onEnd; surfaceFormat raw; fields (TMean);
        surfaces {{ mid {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point (0 {0.25 * case.cell_size:.8g} 0); normal (0 1 0); }} interpolate false; }} }} }}
    {' '.join(f'''{name} {{ type surfaceFieldValue; libs (fieldFunctionObjects); region fluid; regionType sampledSurface; name {name}; writeFields false; log false;
        sampledSurfaceDict {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point (0 0 {z * case.cell_size:.8g}); normal (0 0 1); }} interpolate false; }}
        operation areaAverage; fields (p_rgh); executeControl timeStep; executeInterval 10; writeControl timeStep; writeInterval 10; }}''' for name, z in planes.items())}
    out_flow {{ type surfaceFieldValue; libs (fieldFunctionObjects); region fluid; regionType patch; name outlet; writeFields false; log false; operation sum; fields (phi);
        executeControl timeStep; executeInterval 10; writeControl timeStep; writeInterval 10; }}
    out_temperature {{ type surfaceFieldValue; libs (fieldFunctionObjects); region fluid; regionType patch; name outlet; writeFields false; log false; operation weightedAverage;
        weightField phi; fields (T h); executeControl timeStep; executeInterval 10; writeControl timeStep; writeInterval 10; }}
    hot_mean {{ type surfaceFieldValue; libs (fieldFunctionObjects); region solid; regionType patch; name gas_side; writeFields false; log false; operation areaAverage; fields (T);
        executeControl timeStep; executeInterval 10; writeControl timeStep; writeInterval 10; }}
}}""")
    for r in ("", "fluid/", "solid/"):
        dictionary(f"system/{r}decomposeParDict", "numberOfSubdomains 4; method scotch;")
    dictionary("system/fvSchemes", "ddtSchemes {} gradSchemes {} divSchemes {} laplacianSchemes {} interpolationSchemes {} snGradSchemes {}")
    dictionary("system/fvSolution", "")
    dictionary("system/fluid/fvSchemes", """
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; grad(p_rgh) Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,K) bounded Gauss linear;
    div(phi,h) bounded Gauss linearUpwind grad(h);
    div(phi,k) bounded Gauss limitedLinear 1;
    div(phi,omega) bounded Gauss limitedLinear 1;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.5; }
wallDist { method meshWave; }""".replace("corrected 0.5", f"corrected {case.correction:g}"))
    rho = q["density"]
    dictionary("system/fluid/fvSolution", f"""
solvers
{{
    "rho.*" {{ solver PCG; preconditioner DIC; tolerance 1e-9; relTol 0; }}
    p_rgh {{ solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.02; }}
    "(U|h|k|omega)" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-10; relTol 0.02; }}
}}
SIMPLE {{ momentumPredictor yes; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue {P_REF:g}; rhoMin {0.5 * rho.min():.5g}; rhoMax {1.2 * rho.max():.5g}; }}
relaxationFactors {{ fields {{ rho 0.5; p_rgh 0.3; }} equations {{ U 0.6; h 0.6; "(k|omega)" 0.5; }} }}""")
    dictionary("system/solid/fvSchemes", """
ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; } divSchemes { default none; }
laplacianSchemes { default Gauss linear limited corrected 0.5; } interpolationSchemes { default linear; } snGradSchemes { default limited corrected 0.5; }""".replace("corrected 0.5", f"corrected {case.correction:g}"))
    dictionary("system/solid/fvSolution", """
solvers { h { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0.01; } }
SIMPLE { nNonOrthogonalCorrectors 1; }
relaxationFactors { equations { h 0.95; } }""")
    dictionary("system/fluid/fvOptions", f"limit {{ type limitTemperature; active yes; selectionMode all; min {t[0] + 1:g}; max {t[-1] - 1:g}; }}")

    def field(region: str, name: str, dims: str, value: str, patches: dict[str, str], kind: str = "volScalarField") -> None:
        body = "\n".join(f'    "{p}" {{ {e} }}' for p, e in patches.items())
        put(f"0/{region}/{name}", _foam(kind, name, f"dimensions {dims};\ninternalField uniform {value};\nboundaryField\n{{\n    \"per_.*\" {{ type cyclic; }}\n{body}\n}}"))

    k0 = 0.02 * u_in**2
    om0 = np.sqrt(k0) / (0.09**0.25 * 0.07 * dh)
    tb, th = case.temperature, float(model["cold_wall"].mean())
    couple = lambda method, v: f"type compressible::turbulentTemperatureRadCoupledMixed; Tnbr T; kappaMethod {method}; value uniform {v:.6g};"  # noqa: E731
    wall = "(wet.*|cut|cold)"
    field("fluid", "U", "[0 1 -1 0 0 0 0]", f"(0 0 {u_in:.6g})", {"inlet": f"type fixedValue; value uniform (0 0 {u_in:.8g});",
          "outlet": "type pressureInletOutletVelocity; value uniform (0 0 0);", wall: "type noSlip;"}, "volVectorField")
    field("fluid", "p_rgh", "[1 -1 -2 0 0 0 0]", f"{P_REF:g}", {"outlet": f"type fixedValue; value uniform {P_REF:g};", f"(inlet|{wall[1:-1]})": f"type fixedFluxPressure; value uniform {P_REF:g};"})
    field("fluid", "p", "[1 -1 -2 0 0 0 0]", f"{P_REF:g}", {f"(inlet|outlet|{wall[1:-1]})": f"type calculated; value uniform {P_REF:g};"})
    field("fluid", "T", "[0 0 0 1 0 0 0]", f"{tb:.6g}", {"inlet": f"type fixedValue; value uniform {tb:.6g};", "outlet": f"type inletOutlet; inletValue uniform {tb:.6g}; value uniform {tb:.6g};",
          "wet.*": couple("fluidThermo", tb), "(cut|cold)": "type zeroGradient;"})
    field("fluid", "k", "[0 2 -2 0 0 0 0]", f"{k0:.6g}", {"inlet": f"type fixedValue; value uniform {k0:.6g};", "outlet": f"type inletOutlet; inletValue uniform {k0:.6g}; value uniform {k0:.6g};",
          wall: f"type kqRWallFunction; value uniform {k0:.6g};"})
    field("fluid", "omega", "[0 0 -1 0 0 0 0]", f"{om0:.6g}", {"inlet": f"type fixedValue; value uniform {om0:.6g};", "outlet": f"type inletOutlet; inletValue uniform {om0:.6g}; value uniform {om0:.6g};",
          wall: f"type omegaWallFunction; blending tanh; value uniform {om0:.6g};"})
    field("fluid", "nut", "[0 2 -1 0 0 0 0]", "0", {"(inlet|outlet)": "type calculated; value uniform 0;", wall: "type nutUSpaldingWallFunction; value uniform 0;"})
    field("fluid", "alphat", "[1 -1 -1 0 0 0 0]", "0", {"(inlet|outlet)": "type calculated; value uniform 0;", wall: "type compressible::alphatJayatillekeWallFunction; Prt 0.85; value uniform 0;"})
    field("solid", "T", "[0 0 0 1 0 0 0]", f"{th:.6g}", {
          "gas_side": f"type externalWallHeatFluxTemperature; mode coefficient; h uniform {case.gas_coefficient:.8g}; Ta constant {case.gas_temperature:.8g}; kappaMethod solidThermo; value uniform {th:.6g};",
          "wet.*": couple("solidThermo", th), "(lattice_end|solid_end)": "type zeroGradient;"})
    field("solid", "p", "[1 -1 -2 0 0 0 0]", f"{P_REF:g}", {"(gas_side|wet.*|lattice_end|solid_end)": f"type calculated; value uniform {P_REF:g};"})
    put("run.sh", _RUN)
    put("take_field.sh", _TAKE)
    # constant-property flow for the start
    nu = float(fluid.wall(tb, case.pressure)["viscosity"]) / rho_in
    put("precursor/density", f"{rho_in:.8g}\n")
    put("precursor/limit", f"{50 * u_in:.6g}\n")
    ladder = [r for r in (300.0, 3e3, 3e4) if r < 0.5 * u_in * dh / nu] + [u_in * dh / nu]
    put("precursor/viscosity", "".join(f"{u_in * dh / r:.8g} {200 * (i + 1)}\n" for i, r in enumerate(ladder)))
    dictionary("precursor/constant/transportProperties", f"transportModel Newtonian; nu {nu:.8g};")
    dictionary("precursor/constant/turbulenceProperties", "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }")
    dictionary("precursor/system/decomposeParDict", "numberOfSubdomains 4; method scotch;")
    extremes = "extremes {{ type fieldMinMax; libs (fieldFunctionObjects); {} mode magnitude; fields ({}); log true; executeControl timeStep; writeControl timeStep; }}"
    dictionary("precursor/system/controlDict", f"""
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime 200; deltaT 1; writeControl timeStep; writeInterval 200; purgeWrite 1;
writeFormat ascii; writePrecision 10; timeFormat general; runTimeModifiable false; functions {{ {extremes.format("", "U p")} }}""")
    first_order = lambda v: v.replace("linearUpwind grad(U)", "upwind").replace("linearUpwind grad(h)", "upwind").replace("limitedLinear 1", "upwind")  # noqa: E731
    dictionary("precursor/system/fvSchemes", first_order(_SCHEMES.replace("DDT", "steadyState").replace("BOUNDED", "bounded")).replace("corrected 0.5", "corrected 0.33"))
    dictionary("precursor/system/fvSolution", _SOLUTION.replace("CONSISTENT", "no").replace("RELAX", 'relaxationFactors { fields { p 0.2; } equations { U 0.5; "(k|omega)" 0.5; } }'))
    for name in ("U", "k", "omega", "nut"):
        put(f"precursor/0/{name}", (root / "0/fluid" / name).read_text(encoding="utf-8"))
    put("precursor/0/p", _foam("volScalarField", "p", "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
        f'    "per_.*" {{ type cyclic; }}\n    outlet {{ type fixedValue; value uniform 0; }}\n    "(inlet|{wall[1:-1]})" {{ type zeroGradient; }}\n}}'))
    # start phase
    begin = case.frozen + min(300, case.iterations // 3)
    control = lambda begin: f"""
application chtMultiRegionSimpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {begin}; deltaT 1;
writeControl timeStep; writeInterval 50; purgeWrite 1; writeFormat binary; writePrecision 10; timeFormat general; runTimeModifiable false;
functions {{ {extremes.format("region fluid;", "U p_rgh T")} }}"""  # noqa: E731
    dictionary("start/controlDict", control(begin))
    put("start/fluid/fvSchemes", first_order((root / "system/fluid/fvSchemes").read_text(encoding="utf-8")))
    text = (root / "system/fluid/fvSolution").read_text(encoding="utf-8")
    i = text.index("relaxationFactors")
    rr, rp, ru, rh = case.start_relaxation
    put("start/fluid/fvSolution", text[:i] + f'relaxationFactors {{ fields {{ rho {rr}; p_rgh {rp}; }} equations {{ U {ru}; h {rh}; "(k|omega)" {ru}; }} }}\n')
    if case.frozen:
        dictionary("frozen/controlDict", control(case.frozen))
        put("frozen/fluid/fvSchemes", (root / "start/fluid/fvSchemes").read_text(encoding="utf-8"))
        put("frozen/fluid/fvSolution", text[:i].replace("SIMPLE {", "SIMPLE { frozenFlow yes;") + "relaxationFactors { equations { h 0.9; } }\n")
    return info


def _raw(root: Path, name: str, contains: str) -> np.ndarray | None:
    files = sorted((p for p in (root / "postProcessing" / name).rglob("*.raw") if contains in p.name), key=lambda p: float(p.parent.name))
    return np.loadtxt(files[-1], ndmin=2) if files else None


def read_sector(folder: str | Path) -> dict[str, Any]:
    """Hot-wall temperature, heat flux and pressure loss per lattice cell along the flow, next to the planar model."""
    root = Path(folder)
    info = json.loads((root / "case.json").read_text(encoding="utf-8"))
    c, model = info["case"], {k: np.array(v) for k, v in info["model"].items()}
    L, n = c["cell_size"], c["cells"]
    out: dict[str, Any] = {k: info[k] for k in ("case", "cells", "mesh", "mass_flow", "inlet_velocity", "dh")}

    def series(name: str) -> np.ndarray | None:
        files = sorted(p for r in ("", "fluid", "solid") for p in (root / "postProcessing" / r / name).rglob("*.dat"))
        files.sort(key=lambda p: float(p.parent.name))  # one folder for every (re)start
        if not files:
            return None
        rows = {}
        for f in files:
            for q in f.read_text(errors="replace").splitlines():
                if q.strip() and not q.startswith("#"):
                    v = [float(x) for x in q.replace("(", " ").replace(")", " ").split()]
                    rows[v[0]] = v
        return np.array([rows[k] for k in sorted(rows)]) if rows else None

    s = _raw(root, "hot_side", "TMean_gas_side")
    if s is None:
        s = _raw(root, "hot_side", "gas_side")
    if s is not None:
        cell = np.clip((s[:, 2] / L).astype(int), 0, n - 1)
        q = c["gas_coefficient"] * (c["gas_temperature"] - s[:, 3])
        mid = (np.arange(n) + 0.5) * L
        out["per_cell"] = [{"cell": i + 1, "hot_wall_mean": float(s[cell == i, 3].mean()), "hot_wall_max": float(s[cell == i, 3].max()), "heat_flux": float(q[cell == i].mean()),
                            "model_hot_wall": float(np.interp(mid[i], model["z"], model["hot_wall"])), "model_heat_flux": float(np.interp(mid[i], model["z"], model["heat_flux"]))}
                           for i in range(n)]
    first, last = series("p_first"), series("p_last")
    if first is not None and last is not None:
        k = first[:, 0] > first[-1, 0] - c["average"]
        dp = first[k, 1] - last[k, 1]
        m = np.interp([0.5 * L, (n - 0.5) * L], model["z"], model["pressure"])
        out["pressure_loss"] = {"cfd": float(dp.mean()), "std": float(dp.std()), "model": float(m[0] - m[1])}
    for name, key in (("hot_mean", "hot_wall_history"), ("out_temperature", "outlet_history"), ("out_flow", "outflow_history")):
        v = series(name)
        if v is not None:
            out[key] = v[:: max(1, len(v) // 60)].round(4).tolist()
    for r in ("fluid", "solid"):
        log = root / f"log.checkMesh_{r}"
        out[f"mesh_ok_{r}"] = log.exists() and "Mesh OK" in log.read_text(errors="replace")
    return out
