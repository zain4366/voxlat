"""RocketCEA (GPLv3) against NASA's own package ``cea`` (Apache 2.0) for the reference engine: can we switch?

  pip install cea; python scripts/rocket_cea_compare.py     # needs both packages; writes results/rocket_cea_compare.json
"""

import json

import cea
import numpy as np

from voxlat.rocket import load_rocket_config
from voxlat.rocket.combustion import G0, Combustion
from voxlat.utils import results_dir

cfg = load_rocket_config()
old = Combustion(cfg)
e, pc, mr = cfg.engine, old.chamber_pressure, old.mixture_ratio
print("cea", getattr(cea, "__version__", "?"), "R", cea.R)
print(cea.RocketSolver.solve.__doc__)

names = ["CH4(L)", "O2(L)"]
t_in = np.array([111.643, 90.17])  # K, normal boiling points: the state of CH4(L) and O2(L) in the CEA library
reac = cea.Mixture(names)
prod = cea.Mixture(names, products_from_reactants=True)
weights = reac.of_ratio_to_weights(np.array([0.0, 1.0]), np.array([1.0, 0.0]), mr)
hc = reac.calc_property(cea.ENTHALPY, weights, t_in) / cea.R
print("weights", weights, "hc", hc)


def solve(**kw):
    solver = cea.RocketSolver(prod, reactants=reac, transport=True)
    s = cea.RocketSolution(solver)
    solver.solve(s, weights, pc / 1e5, hc=hc, **kw)
    print("converged", s.converged, "stations", s.num_pts)
    return s


s = solve(pi_p=[pc / cfg.nozzle.exit_pressure])
perf, eps = old.performance, float(s.ae_at[2])
pa = e.ambient_pressure
new = {"cstar": float(np.ravel(s.c_star)[-1]), "chamber_temperature": float(s.T[0]), "expansion_ratio": eps, "isp_vacuum": float(s.Isp_vacuum[2]) / G0}
new["isp_sea_level"] = new["isp_vacuum"] - pa * eps * new["cstar"] / pc / G0
rows = {k: (float(getattr(perf, k)), v) for k, v in new.items()}
for i, st in enumerate(("chamber", "throat", "exit")):
    o = old.state(st)
    rows |= {f"{st} {k}": (a, float(b)) for k, a, b in (
        ("pressure", o.pressure, s.P[i] * 1e5), ("temperature", o.temperature, s.T[i]), ("density", o.density, s.density[i]), ("sound speed", o.sound_speed, s.sonic_velocity[i]),
        ("gamma", o.gamma, s.gamma_s[i]), ("molar mass", o.molar_mass, s.MW[i] * 1e-3), ("cp eq", o.equilibrium.cp, s.cp_eq[i] * 1e3), ("cp frozen", o.frozen.cp, s.cp_fr[i] * 1e3),
        ("viscosity", o.frozen.viscosity, np.ravel(s.viscosity)[i] * 1e-4), ("conductivity eq", o.equilibrium.conductivity, np.ravel(s.conductivity_eq)[i] * 1e-4),
        ("conductivity frozen", o.frozen.conductivity, np.ravel(s.conductivity_fr)[i] * 1e-4), ("Prandtl eq", o.equilibrium.prandtl, np.ravel(s.Pr_eq)[i]),
        ("Prandtl frozen", o.frozen.prandtl, np.ravel(s.Pr_fr)[i]))}
print(f"{'':28s}{'RocketCEA':>14s}{'NASA cea':>14s}{'change':>10s}")
for k, (a, b) in rows.items():
    print(f"{k:28s}{a:14.6g}{b:14.6g}{b / a - 1:10.2%}")
(results_dir() / "rocket_cea_compare.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
for n in (1, 2):
    try:
        f = solve(pi_p=[pc / cfg.nozzle.exit_pressure], n_frz=n)
        print("n_frz", n, "Isp vacuum", np.array(f.Isp_vacuum) / G0, "RocketCEA frozen from the throat, sea level", perf.isp_sea_level_frozen,
              "here", float(f.Isp_vacuum[2]) / G0 - pa * float(f.ae_at[2]) * float(np.ravel(f.c_star)[-1]) / pc / G0)
    except Exception as err:  # noqa: BLE001
        print("n_frz", n, type(err), err)
