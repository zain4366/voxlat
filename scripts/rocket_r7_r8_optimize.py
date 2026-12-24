"""Tasks R7 and R8: optimize the jacket families and compare them.

  python scripts/rocket_r7_r8_optimize.py run --families graded c1_channels --methods nsga2 --seeds 0 --pop 80 --gen 30 --jobs 5
  python scripts/rocket_r7_r8_optimize.py run --families graded --methods sobol qnehvi --seeds 0 1 2 3 4 --budget 200
  python scripts/rocket_r7_r8_optimize.py report          # ~40 s

One evaluation takes about 0.1 s of wall time with 5 processes, so 80 x 30 proposals need about 5 min. Finished runs are skipped
unless --overwrite is given. Runs are stored as results/rocket_opt/<closure>/<family>_<method>_s<seed>.csv.

--property-scale S (before the command) scales the supercritical property exponents of the lattice families (Task R10 finds about 0.76);
such runs are kept under <closure>_property76, and the report takes the channels from the normal runs.

Report: results/rocket_r7_r8_<closure>.json, rocket_r7_table_<closure>.csv, results/rocket_designs/<closure>_<family>_<which>.json,
results/figures/rocket_r8_fronts_<closure>.png, rocket_r8_designs_<closure>.png
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from voxlat.rocket import load_rocket_config  # noqa: E402
from voxlat.rocket import optimize as ro  # noqa: E402
from voxlat.rocket.closures import TurbulentClosure  # noqa: E402
from voxlat.rocket.lattice_jacket import JacketOptions  # noqa: E402
from voxlat.utils import results_dir, run_record, save_figure  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#52514e", "#d9d8d4"
LABEL = {"graded": "graded lattice (this work)", "c1_channels": "C1 milled channels", "c2_gyroid": "C2 uniform gyroid",
         "c3_density": "C3 density-graded lattice"}
STYLE = {"graded": (BLUE, "o"), "c1_channels": (ORANGE, "s"), "c2_gyroid": (AQUA, "^"), "c3_density": (YELLOW, "D")}
CLOSURE = TurbulentClosure.load().source
RUNS = results_dir() / "rocket_opt" / CLOSURE
SCALE = 1.0


def options(family):
    """Keyword arguments of the evaluation; the scale never applies to channels, whose correction was fitted to smooth tubes."""
    if SCALE == 1.0 or family == "c1_channels":
        return {}
    return {"options": JacketOptions(stations=101, exponents=tuple(SCALE * e for e in JacketOptions().exponents))}


def run(a):
    RUNS.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for family in a.families:
            for method in a.methods:
                path = RUNS / f"{family}_{method}_s{seed}.csv"
                if path.exists() and not a.overwrite:
                    print("exists", path.name)
                    continue
                t, p = time.time(), ro.RocketProblem(family, n_jobs=a.jobs, **options(family))
                if method == "nsga2":
                    ro.run_nsga2(p, pop_size=a.pop, n_gen=a.gen, seed=seed)
                elif method == "sobol":
                    ro.run_sobol(p, a.budget, seed=seed)
                else:
                    ro.run_qnehvi(p, a.budget, seed=seed)
                p.table().to_csv(path, index=False, float_format="%.8g")
                print(f"{path.name}: {len(p.records)} evaluations, {time.time() - t:.0f} s, hypervolume {ro.hypervolume_of(p.table()):.4f}", flush=True)


def x_of(row, family):
    return row[[f"x{i:02d}" for i in range(ro.FAMILIES[family].n_var)]].to_numpy(float)


def report(_):
    files = sorted(RUNS.glob("*.csv"))
    if SCALE != 1.0:
        files = [p for p in files if not p.name.startswith("c1_")] + sorted((RUNS.parent / TurbulentClosure.load().source).glob("c1_*.csv"))
    if not files:
        raise SystemExit("no runs yet")
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    hv = runs.groupby(["family", "method", "seed"])[runs.columns.tolist()].apply(ro.hypervolume_of).rename("hypervolume").reset_index()
    fronts = {f: ro.front(runs[runs.family == f]) for f in ro.FAMILIES if (runs.family == f).any()}
    fronts = {f: t for f, t in fronts.items() if len(t)}
    rows, designs = [], {}
    for f, t in fronts.items():
        pick = {"knee": t.iloc[ro.knee_index(ro.objectives(t))], "coolest": t.loc[t.max_hot_wall_temperature.idxmin()],
                "lowest_dp": t.loc[t.pressure_drop.idxmin()]}
        # like for like: coolest wall with at most 5 bar and 10 bar of pressure drop
        for cap in (5e5, 1e6):
            s = t[t.pressure_drop <= cap]
            if len(s):
                pick[f"coolest_{cap / 1e5:.0f}bar"] = s.loc[s.max_hot_wall_temperature.idxmin()]
        for which, row in pick.items():
            x = x_of(row, f)
            designs[f, which] = ro.save_design(results_dir() / "rocket_designs" / f"{CLOSURE}_{f}_{which}.json", f, x, selection=which, **options(f))
            for flow in (0.8, 1.0, 1.2):
                r = ro.evaluate_design(ro.FAMILIES[f].design(x), flow=flow, **options(f))
                rows.append({"family": f, "design": which, "flow": flow, **r.summary(), "worst_constraint": max(r.constraints, key=r.constraints.get)})
    table = pd.DataFrame(rows)
    table.to_csv(results_dir() / f"rocket_r7_table_{CLOSURE}.csv", index=False, float_format="%.6g")
    out = {"closure": CLOSURE, "property_scale": SCALE, "hypervolume": hv.to_dict("records"), "front_sizes": {f: len(t) for f, t in fronts.items()},
           "evaluations": runs.groupby(["family", "method"]).size().unstack(fill_value=0).to_dict("index"),
           "record": run_record(load_rocket_config(), script="rocket_r7_r8_optimize")}
    (results_dir() / f"rocket_r7_r8_{CLOSURE}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, layout="constrained")
    for f, t in fronts.items():
        c, m = STYLE[f]
        for a, x in ((ax[0], t.pressure_drop / 1e5), (ax[1], t.mass)):
            a.scatter(x, t.max_hot_wall_temperature, s=22, color=c, marker=m, edgecolor="white", linewidth=0.6, label=LABEL[f])
    ax[0].set(xscale="log", xlabel="pressure drop (bar)", ylabel="peak hot-wall temperature (K)")
    ax[1].set(xlabel="jacket mass (kg)")
    for a in ax:
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=4, fontsize=9)
    note = "" if CLOSURE == "cfd" else " (interim lattice closures)" if SCALE == 1.0 else f", property correction of the lattices x {SCALE:g}"
    fig.suptitle(f"Non-dominated designs of three objectives{note}", fontsize=11)
    save_figure(fig, f"rocket_r8_fronts_{CLOSURE}")

    show = [f for f in ("graded", "c3_density") if (f, "knee") in designs]
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 8.0), sharex=True, layout="constrained")
    for f in show:
        d = designs[f, "knee"]
        x = np.array(d["axial_position_m"]) * 1e3
        for a, (k, scale, name) in zip(ax, (("rho", 1, "relative density"), ("w", 1, "blend w (0 gyroid, 1 diamond)"),
                                            ("cell_size", 1e3, "cell size L (mm)"), ("gap", 1e3, "gap h (mm)")), strict=True):
            a.plot(x, np.array(d["fields"][k]) * scale, color=STYLE[f][0], lw=2, label=LABEL[f])
            a.set_ylabel(name, fontsize=9)
            a.grid(True, color=GRID, lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].set_title(f"Knee designs{note}", fontsize=11)
    ax[-1].set_xlabel("distance from the throat (mm)")
    save_figure(fig, f"rocket_r8_designs_{CLOSURE}")
    print(hv.to_string(index=False))
    cols = ["family", "design", "flow", "max_hot_wall_temperature", "pressure_drop", "outlet_temperature", "mass", "life_cycles", "feasible"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--property-scale", type=float, default=1.0)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--families", nargs="+", default=list(ro.FAMILIES), choices=list(ro.FAMILIES))
    r.add_argument("--methods", nargs="+", default=["nsga2"], choices=["nsga2", "sobol", "qnehvi"])
    r.add_argument("--seeds", nargs="+", type=int, default=[0])
    r.add_argument("--pop", type=int, default=80)
    r.add_argument("--gen", type=int, default=30)
    r.add_argument("--budget", type=int, default=200)
    r.add_argument("--jobs", type=int, default=5)
    r.add_argument("--overwrite", action="store_true")
    r.set_defaults(f=run)
    sub.add_parser("report").set_defaults(f=report)
    a = ap.parse_args()
    if a.property_scale != 1.0:
        SCALE = a.property_scale
        CLOSURE = f"{CLOSURE}_property{100 * SCALE:.0f}"
        RUNS = RUNS.parent / CLOSURE
    a.f(a)
