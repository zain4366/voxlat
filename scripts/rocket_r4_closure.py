"""Task R4: friction and Nusselt closures from the periodic-cell CFD (results/rocket_cfd/r4_*.json, GitHub Actions).

  python scripts/rocket_r4_closure.py            # tables, fit, comparison, figure; writes models/rocket_turbulent_closure.json

Creeping-flow points give the permeability (checked against the Task 4 law), the turbulent ones the closure.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from voxlat.closures import empirical as emp  # noqa: E402
from voxlat.rocket import closures as rc  # noqa: E402
from voxlat.rocket.cfd import fit_closure, result_table  # noqa: E402
from voxlat.utils.paths import figures_dir, models_dir, results_dir  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {0.0: "#2a78d6", 0.5: "#eb6834", 1.0: "#1baf7a"}
NAME = {0.0: "gyroid", 0.5: "blend w = 0.5", 1.0: "diamond"}
MARK = {0.25: "o", 0.40: "s", 0.55: "^"}


def mesh_study(t):
    """Difference of the working mesh (and the coarse one) from the finest, same cell and Reynolds number."""
    q = t[(t.w == 0) & (t.rho == 0.40)]
    fine = q[q.base == q.base.max()].set_index(["re_nominal", "pr"])
    rows = []
    for base, g in q.groupby("base"):
        for _, r in g.iterrows():
            key = (r.re_nominal, r.pr)
            if key in fine.index:
                f = fine.loc[key]
                rows.append({"base": int(base), "re": r.re_nominal, "pr": r.pr, "cells": int(r["cells"]), "f": r.f, "Nu": r.Nu,
                             "f_vs_fine": r.f / f.f - 1, "Nu_vs_fine": r.Nu / f.Nu - 1})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true", help="do not write the model file")
    a = ap.parse_args()
    t = result_table(results_dir() / "rocket_cfd")
    t.to_csv(results_dir() / "rocket_r4_cells.csv", index=False)
    study = mesh_study(t)
    main_set = t[(t.base == 40) & ~t.case.str.contains("check")]

    creep = main_set[main_set.re_nominal == 1].drop_duplicates("case")
    permeability = []
    for _, r in creep.iterrows():
        k = 2 * r.dh**2 / (r.f * r.re) * r.porosity  # superficial
        lit = [float(emp.gajetti2025_permeability(1 - r.rho, n)) for n in ("gyroid", "diamond")]
        permeability.append({"w": r.w, "rho": r.rho, "K_over_L2": k, "literature": float(np.exp((1 - r.w) * np.log(lit[0]) + r.w * np.log(lit[1])))})

    fit = fit_closure(main_set)
    interim = rc.TurbulentClosure()
    turb = main_set[(main_set.re >= 900) & ~main_set.laminar]
    fit["against_interim"] = {
        "f": [float(v) for v in np.percentile(turb.f / interim.friction(turb.re, turb.rho, turb.w), [0, 50, 100])],
        "Nu": [float(v) for v in np.percentile(turb.Nu / interim.nusselt(turb.re, turb.pr, turb.rho, turb.w), [0, 50, 100])]}
    fit.update(mesh_study=study, permeability=permeability, turbulence_model="k-omega SST, y+ about 1", cells=int(turb["case"].nunique()))
    if not a.no_model:
        (models_dir() / rc.CFD_MODEL_FILE).write_text(json.dumps(fit, indent=1), encoding="utf-8")
    print(json.dumps({k: fit[k] for k in ("f", "Nu", "error", "against_interim")}, indent=1))
    print("permeability", *(f"w {p['w']} rho {p['rho']}: {p['K_over_L2']:.5f} (lit {p['literature']:.5f})" for p in permeability), sep="\n  ")
    for r in study:
        print("mesh", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("not settled:", *(f"{r.case} Re {r.re_nominal:g} std {r.f_std:.1%} drift {r.f_drift:.1%}" for _, r in turb.drop_duplicates(["case", "re_nominal"]).iterrows()
                            if r.f_std > 0.02 or abs(r.f_drift) > 0.01), sep="\n  ")

    law = rc.TurbulentClosure(source="cfd", coefficients=fit)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.4), layout="constrained")
    x = np.geomspace(1e3, 3e5, 80)
    for w in COLOR:
        for rho in MARK:
            q = turb[(turb.w == w) & (turb.rho == rho)]
            for i, (col, d) in enumerate((("f", q.drop_duplicates("re_nominal")), ("Nu", q[q.pr == q.pr.min()]))):
                ax[i].scatter(d.re, d[col], s=30, marker=MARK[rho], color=COLOR[w], edgecolor="white", linewidth=0.6, zorder=3)
        ax[0].plot(x, law.friction(x, 0.40, w), color=COLOR[w], lw=2)
        ax[1].plot(x, law.nusselt(x, 0.7, 0.40, w), color=COLOR[w], lw=2)
    y = np.geomspace(500, 7e3, 30)
    ax[0].plot(y, rc.prusack2024_friction(y), color=MUTED, lw=1.4, ls="--")
    ax[1].plot(y, rc.prusack2024_nusselt(y, 0.7), color=MUTED, lw=1.4, ls="--")
    y = np.geomspace(5e3, 5e4, 30)
    ax[1].plot(y, rc.brambati2024_nusselt(y, 0.7), color=MUTED, lw=1.4, ls=":")
    for i, (lab, title) in enumerate((("Darcy friction factor f", "Friction"), ("Nu (Pr = 0.7)", "Heat transfer"))):
        ax[i].set(xscale="log", yscale="log", xlabel="Pore Reynolds number U D$_h$ / ν", ylabel=lab)
        ax[i].set_title(title, loc="left", fontsize=11)
        ax[i].grid(True, which="major", color=GRID, lw=0.6)
        ax[i].spines[["top", "right"]].set_visible(False)
        ax[i].tick_params(colors=MUTED)
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=COLOR[w], lw=2, label=f"{NAME[w]}, fit at density 0.40") for w in COLOR]
    h += [Line2D([], [], color=MUTED, marker=MARK[r], ls="", label=f"CFD, density {r:.2f}") for r in MARK]
    h += [Line2D([], [], color=MUTED, lw=1.4, ls="--", label="Prusack 2024, sheet gyroid, test"),
          Line2D([], [], color=MUTED, lw=1.4, ls=":", label="Brambati 2024, thin sheets, CFD")]
    fig.legend(handles=h, loc="outside lower center", ncols=3, frameon=False, fontsize=8.5)
    fig.savefig(figures_dir() / "rocket_r4_closure.png", dpi=200)


if __name__ == "__main__":
    main()
