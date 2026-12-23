"""Task R5: error of the bulk closures in gaps of few cells at turbulent Reynolds numbers (results/rocket_cfd/r5_*.json).

  python scripts/rocket_r5_gap.py            # table, fit, figures; writes models/rocket_gap_correction.json

Outputs: results/rocket_r5_strips.csv, results/rocket_r5_fit.json, models/rocket_gap_correction.json,
results/figures/rocket_r5_error_vs_n.png (main figure), rocket_r5_slices.png (flow and temperature near the walls).
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from voxlat.geometry.tpms import level_set, threshold_from_table  # noqa: E402
from voxlat.rocket import closures as rc  # noqa: E402
from voxlat.rocket.cfd import fit_gap, gap_table  # noqa: E402
from voxlat.utils.paths import figures_dir, models_dir, results_dir  # noqa: E402

MUTED, GRID = "#52514e", "#e4e3df"
RAMP = {0.25: "#86b6ef", 0.40: "#2a78d6", 0.55: "#104281"}  # density is ordered: one hue, light to dark
MARK = {0.25: "o", 0.40: "s", 0.55: "^"}
NAME = {0.0: "Gyroid", 0.5: "Blend, w = 0.5", 1.0: "Diamond"}
DATA = results_dir() / "rocket_cfd"


def error_figure(t, gap, re_=1e4, pr=1.5):
    fig, ax = plt.subplots(2, 3, figsize=(9.6, 5.8), sharex=True, sharey="row", layout="constrained")
    q = t[(t.re_nominal == re_) & (t.pr == pr) & np.isfinite(t.f_ratio) & (t.f_drift.abs() < 0.15)]
    x = np.geomspace(0.75, 4, 60)
    for j, w in enumerate(NAME):
        for i, (col, key) in enumerate((("f_ratio", "friction"), ("Nu_ratio", "nusselt"))):
            a = ax[i, j]
            a.axhline(0, color=MUTED, lw=0.8)
            for rho in RAMP:
                g = q[(q.w == w) & (q.rho == rho)].groupby("n")[col].agg(["mean", "min", "max"])
                if len(g):
                    y = 100 * (g - 1)
                    a.errorbar(g.index, y["mean"], yerr=[y["mean"] - y["min"], y["max"] - y["mean"]], color=RAMP[rho], marker=MARK[rho], ms=5.5, lw=0, elinewidth=1.2, capsize=2.5)
                    a.plot(x, 100 * (gap.factor(key, x, re_, rho, w) - 1), color=RAMP[rho], lw=1.8)
            a.set_xscale("log")
            a.set_xticks([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"])
            a.minorticks_off()
            a.grid(True, color=GRID, lw=0.6)
            a.set_axisbelow(True)
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(colors=MUTED)
        ax[0, j].set_title(NAME[w], loc="left", fontsize=11)
        ax[1, j].set_xlabel("cells across the gap, N")
    ax[0, 0].set_ylabel("friction, strip against bulk (%)")
    ax[1, 0].set_ylabel("lattice heat transfer,\nstrip against bulk (%)")
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=RAMP[r], marker=MARK[r], lw=1.8, label=f"density {r:.2f}") for r in RAMP]
    fig.legend(handles=h, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.suptitle(f"Re = {re_:,.0f}, Pr = {pr:g}. Points: CFD, mean and range over the cut phases. Lines: fit", fontsize=10, x=0.01, ha="left")
    fig.savefig(figures_dir() / "rocket_r5_error_vs_n.png", dpi=200)
    plt.close(fig)


def slice_figure(w=0.0, rho=0.40, re_="10000", cells=(1.0, 2.0, 4.0)):
    from scipy.interpolate import NearestNDInterpolator

    files = {n: DATA / f"r5_w{round(100 * w):03d}_r{round(100 * rho)}_n{round(100 * n):03d}_p00.npz" for n in cells}
    files = {n: p for n, p in files.items() if p.exists()}
    if not files:
        print("no slices yet")
        return
    c = float(threshold_from_table(w, rho))
    fig, ax = plt.subplots(2, len(files), figsize=(1.6 + 1.6 * sum(files), 4.6), width_ratios=list(files), layout="constrained", squeeze=False)
    for j, (n, p) in enumerate(files.items()):
        d = np.load(p)[re_]
        x, z = np.meshgrid(np.linspace(0, n, int(160 * n)), np.linspace(0, 1, 160), indexing="ij")
        solid = level_set(x, np.full_like(x, 0.25), z, w) < c
        for i, (col, cmap, lab, top) in enumerate(((2, "Blues", "axial velocity / mean", 2.5), (4, "Oranges", "temperature above the bulk,\nheated wall only (scaled)", 1.0))):
            v = d[:, col]
            v = v / np.percentile(v, 99.5) if i else v
            img = np.ma.masked_array(NearestNDInterpolator(d[:, :2], v)(x, z), solid)
            m = ax[i, j].pcolormesh(x, z, img, cmap=cmap, vmin=0, vmax=top, shading="auto", rasterized=True)
            ax[i, j].set_facecolor("#c9c8c4")
            ax[i, j].set_aspect("equal")
            ax[i, j].tick_params(colors=MUTED, labelsize=8)
            if j == len(files) - 1:
                fig.colorbar(m, ax=ax[i, :], shrink=0.8, label=lab)
        ax[0, j].set_title(f"N = {n:g}", loc="left", fontsize=10)
        ax[1, j].set_xlabel("distance from the heated wall / L", fontsize=8.5)
    ax[0, 0].set_ylabel("flow direction / L", fontsize=8.5)
    ax[1, 0].set_ylabel("flow direction / L", fontsize=8.5)
    fig.savefig(figures_dir() / "rocket_r5_slices.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-model", action="store_true", help="do not write the model file")
    a = ap.parse_args()
    t = gap_table(DATA)
    t.to_csv(results_dir() / "rocket_r5_strips.csv", index=False, float_format="%.6g")
    fit = fit_gap(t)
    fit["cases"] = int(t["case"].nunique())
    fit["cross_heating"] = {str(n): float(v) for n, v in t.groupby("n").cross.mean().items()}
    (results_dir() / "rocket_r5_fit.json").write_text(json.dumps(fit, indent=1), encoding="utf-8")
    if not a.no_model:
        (models_dir() / rc.GAP_MODEL_FILE).write_text(json.dumps(fit, indent=1), encoding="utf-8")
    print(json.dumps(fit, indent=1))
    print(t[t.pr == 1.5].pivot_table(index=["w", "rho", "re_nominal"], columns="n", values=["f_ratio", "Nu_ratio"]).round(3).to_string())
    bad = t[(t.f_drift.abs() > 0.03) | ((t.force_balance - 1).abs() > 0.05)].drop_duplicates(["case", "re_nominal"])
    print("not settled:", *(f"{r.case} Re {r.re_nominal:g} drift {r.f_drift:.1%} balance {r.force_balance:.3f}" for _, r in bad.iterrows()), sep="\n  ")
    gap = rc.GapCorrection(friction=tuple(fit["friction"]), nusselt=tuple(fit["nusselt"]))
    error_figure(t, gap)
    slice_figure()


if __name__ == "__main__":
    main()
