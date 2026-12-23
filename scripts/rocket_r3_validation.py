"""Task R3: validate the 1D channel model against Haemisch et al. 2019 and calibrate the methane correction (~1 min).

  python scripts/rocket_r3_validation.py [--jobs 4]

The measured mean heat flux is imposed, so only the coolant side is tested. Two flow splits are run as bounds:
"equal" (a quarter of the segment flow per sector) and "reported" (sector Q1 flow implied by the published q/G).
The exponents (a, b) of Nu = Nu_Gnielinski (rho_w/rho_b)^a (cp_avg/cp_b)^b are fitted to the 48 hot-wall temperatures;
the leave-one-test-out error is the honest accuracy (all sectors of a hot-fire test are left out together).

Outputs: results/rocket_r3_validation.csv, results/rocket_r3_summary.json, results/figures/rocket_r3_validation.png
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from voxlat.rocket import load_haemisch2019  # noqa: E402
from voxlat.rocket.fluid import coolant  # noqa: E402
from voxlat.rocket.regen1d import CALIBRATED_EXPONENTS, ChannelGeometry, solve_channels  # noqa: E402
from voxlat.utils import results_dir, run_record, save_figure  # noqa: E402

A_GRID, B_GRID = np.arange(0.10, 0.4001, 0.05), np.arange(0.30, 1.1001, 0.20)
SPLITS = ("equal", "reported")
CASES = load_haemisch2019()


def simulate(key, split, correlation, exponents=None, n=61):
    k = CASES[key]
    m = k.mass_flow if split == "equal" or k.mass_flux_reported is None else k.mass_flux_reported * k.channels * k.channel_area
    geo = ChannelGeometry(np.linspace(0, k.length, n), k.inner_diameter / 2, k.width, k.height, k.channels,
                          k.hot_wall_thickness, k.conductivity, k.roughness, arc=0.25)
    return solve_channels(geo, coolant(), mass_flow=m, inlet_temperature=k.inlet_temperature, inlet_pressure=k.inlet_pressure,
                          hot_flux=lambda t: np.full_like(t, k.heat_flux), correlation=correlation, exponents=exponents, tol=1e-5)


def residual(key, split, correlation, exponents=None):
    r, t = simulate(key, split, correlation, exponents), CASES[key].wall_temperature
    return np.interp(t["x_plot"], r.path, r.hot_wall_temperature) - t["T"].to_numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=4)
    jobs = ap.parse_args().jobs
    coolant()  # build the property table once, before the workers start
    keys = list(CASES)
    pairs = [(a, b) for a in A_GRID for b in B_GRID]
    flat = Parallel(n_jobs=jobs)(delayed(residual)(k, s, "calibrated", ab) for s in SPLITS for ab in pairs for k in keys)
    res = np.array(flat).reshape(len(SPLITS), len(A_GRID), len(B_GRID), len(keys), -1)

    test = np.array([k[0] for k in keys])
    fits = {}
    for i, split in enumerate(SPLITS):
        interp = RegularGridInterpolator((A_GRID, B_GRID), res[i])

        def fit(mask, interp=interp):
            def cost(ab):
                return float(np.sqrt(np.mean(interp(ab).reshape(len(keys), -1)[mask] ** 2)))
            start = min(pairs, key=cost)
            bounds = [(A_GRID[0], A_GRID[-1]), (B_GRID[0], B_GRID[-1])]
            return minimize(cost, start, method="Nelder-Mead", bounds=bounds).x

        best = fit(np.ones(len(keys), bool))
        held = np.concatenate([interp(fit(test != t)).reshape(len(keys), -1)[test == t].ravel() for t in dict.fromkeys(test)])
        inside = interp(best)
        fits[split] = {"exponents": best.tolist(), "rms_fit": float(np.sqrt(np.mean(inside**2))), "bias_fit": float(inside.mean()),
                       "rms_leave_one_test_out": float(np.sqrt(np.mean(held**2))), "max_abs_leave_one_test_out": float(np.abs(held).max()),
                       "loo_exponents": [fit(test != t).tolist() for t in dict.fromkeys(test)]}

    rows, stats = [], {}
    for split in SPLITS:
        for corr in ("gnielinski", "jackson", "bishop", "calibrated"):
            sims = Parallel(n_jobs=jobs)(delayed(simulate)(k, split, corr) for k in keys)
            for k, r in zip(keys, sims, strict=True):
                c = CASES[k]
                for x, t in zip(c.wall_temperature["x_plot"], c.wall_temperature["T"], strict=True):
                    rows.append(dict(split=split, correlation=corr, case=k[0], sector=k[1], x=x, T_measured=t,
                                     T_model=float(np.interp(x, r.path, r.hot_wall_temperature)),
                                     flux_ratio=c.heat_flux / float(r.mass_flux[0]), htd_threshold=c.htd_threshold,
                                     dp_model=r.pressure_drop, dp_measured=c.inlet_pressure - c.outlet_pressure,
                                     energy_error=r.energy_error))
    df = pd.DataFrame(rows)
    df["error"] = df.T_model - df.T_measured
    df.to_csv(results_dir() / "rocket_r3_validation.csv", index=False, float_format="%.6g")
    for (split, corr), g in df.groupby(["split", "correlation"]):
        stats[f"{split}/{corr}"] = {"bias": g.error.mean(), "rms": float(np.sqrt((g.error**2).mean())), "max_abs": g.error.abs().max()}
    by_sector = df[(df.correlation == "calibrated") & (df.case == "c1") & (df.split == "equal")].groupby("sector").error.agg(["mean", "min", "max"])
    dp = df[(df.correlation == "calibrated") & (df.sector == "Q1") & (df.split == "equal")].drop_duplicates("case")
    grid = [simulate(("y2", "Q1"), "equal", "calibrated", n=n).hot_wall_temperature[-1] for n in (31, 61, 121, 241)]
    out = {"module_exponents": CALIBRATED_EXPONENTS, "fits": fits, "statistics": stats,
           "c1_sector_error": by_sector.to_dict("index"),
           "pressure_drop_ratio_Q1": dict(zip(dp.case, dp.dp_model / dp.dp_measured, strict=True)),
           "grid_convergence_T_out": dict(zip(("31", "61", "121", "241"), grid, strict=True)),
           "max_energy_error": df[df.correlation == "calibrated"].energy_error.max(), "run_record": run_record({"jobs": jobs})}
    (results_dir() / "rocket_r3_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "run_record"}, indent=1, default=float))

    blue, orange, aqua, ink, line = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#d9d8d4"
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 4.0), constrained_layout=True)
    eq = df[df.split == "equal"]
    for corr, col, mark in (("gnielinski", orange, "s"), ("jackson", aqua, "^"), ("calibrated", blue, "o")):
        g = eq[eq.correlation == corr]
        a.scatter(g.T_measured, g.T_model, s=16, color=col, marker=mark, label=corr, alpha=0.8, lw=0)
    lim = (300, 1250)
    a.plot(lim, lim, color=ink, lw=0.9)
    a.set(xlim=(300, 800), ylim=lim, xlabel="measured hot-wall temperature (K)", ylabel="model (K)", title="48 points, equal flow split")
    x = np.linspace(0, 0.2, 61)
    for case, col in (("y1", aqua), ("b4", blue), ("c1", orange)):
        lo, hi = (simulate((case, "Q1"), s, "calibrated").hot_wall_temperature for s in SPLITS)
        b.fill_between(x * 1e3, lo, hi, color=col, alpha=0.2, lw=0)
        b.plot(x * 1e3, lo, color=col, label=f"{case}: q/G = {CASES[case, 'Q1'].heat_flux / CASES[case, 'Q1'].mass_flux / 1e3:.1f} kJ/kg")
        t = CASES[case, "Q1"].wall_temperature
        b.scatter(t["x_plot"] * 1e3, t["T"], color=col, s=22, zorder=3)
    b.set(xlabel="distance from the coolant inlet (mm)", ylabel="hot-wall temperature (K)", ylim=(300, 850),
          title="Sector Q1: model (line, band = flow split), test (dots)")
    for ax in (a, b):
        ax.grid(True, color=line, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    save_figure(fig, "rocket_r3_validation")


if __name__ == "__main__":
    main()
