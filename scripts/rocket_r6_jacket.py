"""Task R6: lattice jacket of the reference engine, profiles, sensitivities and grid check (~15 s).

  python scripts/rocket_r6_jacket.py

Outputs: results/rocket_r6_profiles.csv, rocket_r6_sensitivity.csv, rocket_r6_summary.json,
results/figures/rocket_r6_profiles.png, rocket_r6_sensitivity.png
"""

from __future__ import annotations

import dataclasses
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from voxlat.rocket import load_rocket_config  # noqa: E402
from voxlat.rocket.closures import TurbulentClosure, literature_table  # noqa: E402
from voxlat.rocket.lattice_jacket import JacketOptions, LatticeDesign, LatticeJacket  # noqa: E402
from voxlat.rocket.nozzle import design_engine  # noqa: E402
from voxlat.utils import results_dir, run_record, save_figure  # noqa: E402

BLUE, ORANGE, AQUA, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#d9d8d4"
THROAT = (0.003, 0.003, 0.0018, 0.003, 0.003)  # control values along the path, nozzle exit first
DESIGNS = {
    "uniform gyroid": LatticeDesign(rho=0.40, w=0.0, cell_size=0.002, gap=0.002),
    "uniform diamond": LatticeDesign(rho=0.40, w=1.0, cell_size=0.002, gap=0.002),
    "graded diamond": LatticeDesign(rho=0.40, w=1.0, cell_size=THROAT, gap=THROAT),
}
COLORS = dict(zip(DESIGNS, (BLUE, ORANGE, AQUA), strict=True))


def style(ax, **kw):
    ax.set(**kw)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    cfg = load_rocket_config()
    engine = design_engine(cfg)
    base = TurbulentClosure.load()

    def jacket(closure=base, options=JacketOptions(), config=cfg, **gas):
        return LatticeJacket(config, closure=closure, options=options, engine=engine, **gas)

    j = jacket()
    res, seconds = {}, []
    for name, d in DESIGNS.items():
        t = time.perf_counter()
        res[name] = j.evaluate(d)
        seconds.append(time.perf_counter() - t)
    pd.concat([pd.DataFrame({
        "design": n, "x_m": r.x, "T_hot_wall_K": r.hot_wall_temperature, "T_cold_wall_K": r.cold_wall_temperature,
        "T_solid_K": r.solid_temperature, "T_coolant_K": r.coolant_temperature, "p_coolant_Pa": r.coolant_pressure,
        "q_W_m2": r.heat_flux, "Re": r.reynolds, "h_sf_W_m2K": r.h_interstitial, "fin_efficiency": r.fin_efficiency,
        "N_cells": r.cells_across, "strain_range": r.mechanics.strain_range, "cycles": r.mechanics.cycles})
        for n, r in res.items()]).to_csv(results_dir() / "rocket_r6_profiles.csv", index=False, float_format="%.6g")

    nominal = DESIGNS["graded diamond"]
    r0 = res["graded diamond"]
    liner = lambda **kw: dataclasses.replace(cfg, liner=dataclasses.replace(cfg.liner, **kw))  # noqa: E731
    cases = {
        "lattice Nu: x0.5 / x2": [dict(closure=dataclasses.replace(base, nusselt_multiplier=v)) for v in (0.5, 2.0)],
        "lattice friction: x0.7 / x1.4": [dict(closure=dataclasses.replace(base, friction_multiplier=v)) for v in (0.7, 1.4)],
        "gas-side h (Bartz): x0.8 / x1.2": [dict(calibration=v) for v in (0.8, 1.2)],
        "bare-wall h ratio: 0.5 / 1.5": [dict(options=JacketOptions(wall_ratio=v)) for v in (0.5, 1.5)],
        "cross-gap mixing: 0.03 / 0.3": [dict(options=JacketOptions(dispersion=v)) for v in (0.03, 0.3)],
        "CuCrZr conductivity: 280 / 350": [dict(config=liner(conductivity=v)) for v in (280.0, 350.0)],
        "property exponents: none / R3": [dict(options=JacketOptions(exponents=v)) for v in ((0.0, 0.0), JacketOptions().exponents)],
    }
    rows = []
    for name, pair in cases.items():
        for side, kw in zip(("low", "high"), pair, strict=True):
            r = jacket(**kw).evaluate(nominal)
            rows.append({"parameter": name, "side": side, "T_hot_wall_K": r.max_hot_wall_temperature, "pressure_drop_Pa": r.pressure_drop,
                         "outlet_temperature_K": r.outlet_temperature, "life_cycles": r.life_cycles, "feasible": r.feasible})
    sens = pd.DataFrame(rows)
    sens.to_csv(results_dir() / "rocket_r6_sensitivity.csv", index=False, float_format="%.6g")

    grid = {n: jacket(options=JacketOptions(stations=n)).evaluate(nominal).summary() for n in (81, 161, 321, 641)}
    literature_table().to_csv(results_dir() / "rocket_r4_literature.csv", index=False)
    out = {
        "closure": base.source, "designs": {n: r.summary() | {"constraints": r.constraints} for n, r in res.items()},
        "stations_check": {str(n): {k: g[k] for k in ("max_hot_wall_temperature", "pressure_drop", "life_cycles")} for n, g in grid.items()},
        "seconds_per_evaluation": seconds, "record": run_record(cfg, script="rocket_r6_jacket"),
    }
    (results_dir() / "rocket_r6_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    fig, ax = plt.subplots(3, 1, figsize=(7.2, 8.4), sharex=True, layout="constrained")
    for n, r in res.items():
        ax[0].plot(r.x * 1e3, r.hot_wall_temperature, color=COLORS[n], lw=2, label=n)
        ax[1].plot(r.x * 1e3, r.coolant_temperature, color=COLORS[n], lw=2)
        ax[2].plot(r.x * 1e3, r.coolant_pressure / 1e5, color=COLORS[n], lw=2)
    ax[0].axhline(cfg.liner.max_hot_wall_temperature, color=INK, lw=1, ls="--")
    ax[0].text(res["uniform gyroid"].x.min() * 1e3, cfg.liner.max_hot_wall_temperature + 6, "limit 750 K", color=INK, fontsize=9)
    ax[2].axhline(cfg.coolant.min_outlet_pressure / 1e5, color=INK, lw=1, ls="--")
    ax[2].text(res["uniform gyroid"].x.max() * 1e3, 51, "limit 50 bar", color=INK, fontsize=9, ha="right")
    style(ax[0], ylabel="hot-wall temperature (K)", title="Lattice jacket of the reference engine (coolant flows right to left)")
    style(ax[1], ylabel="coolant temperature (K)")
    style(ax[2], ylabel="coolant pressure (bar)", xlabel="distance from the throat (mm)")
    ax[0].legend(frameon=False, loc="lower left", ncols=3, fontsize=9)
    save_figure(fig, "rocket_r6_profiles")

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True, layout="constrained")
    names = list(cases)
    for a, col, scale, ref in ((ax[0], "T_hot_wall_K", 1.0, r0.max_hot_wall_temperature), (ax[1], "pressure_drop_Pa", 1e-5, r0.pressure_drop)):
        for k, n in enumerate(names):
            for side, c in (("low", BLUE), ("high", ORANGE)):
                v = float(sens[(sens.parameter == n) & (sens.side == side)][col].iloc[0]) * scale
                a.barh(k + (0.19 if side == "high" else -0.19), v - ref * scale, 0.34, left=ref * scale, color=c,
                       label={"low": "first value", "high": "second value"}[side] if k == 0 else None)
        a.axvline(ref * scale, color=INK, lw=1)
    ax[0].set_yticks(range(len(names)), names)
    ax[0].invert_yaxis()
    style(ax[0], xlabel="peak hot-wall temperature (K)")
    style(ax[1], xlabel="pressure drop (bar)")
    ax[1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("Effect of the uncertain inputs on the graded diamond design", fontsize=11)
    save_figure(fig, "rocket_r6_sensitivity")
    for n, r in res.items():
        print(n, {k: float(f"{v:.4g}") for k, v in r.summary().items()})
    print(sens.to_string(index=False), "\n", out["stations_check"], seconds)


if __name__ == "__main__":
    main()
