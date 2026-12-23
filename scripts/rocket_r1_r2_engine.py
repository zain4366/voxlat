"""Tasks R1 and R2: contour, 1D flow and gas-side heat flux of the reference engine (~10 s).

  python scripts/rocket_r1_r2_engine.py

Outputs: results/rocket_r1_contour.csv, results/rocket_r1_r2_summary.json,
results/figures/rocket_r1_contour.png, results/figures/rocket_r2_heat_flux.png
"""

from __future__ import annotations

import dataclasses
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from voxlat.rocket import load_rocket_config  # noqa: E402
from voxlat.rocket.hotgas import HotGas  # noqa: E402
from voxlat.rocket.nozzle import design_engine  # noqa: E402
from voxlat.utils import results_dir, run_record, save_figure  # noqa: E402

BLUE, ORANGE, AQUA, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#d9d8d4"


def style(ax, **kw):
    ax.set(**kw)
    ax.grid(True, color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    cfg = load_rocket_config()
    engine = design_engine(cfg)
    comb, size, contour, flow = engine
    gas = HotGas.from_config(cfg, engine=engine)
    x = gas.x
    f = flow.along(contour, x)
    q = gas.heat_flux(700.0)
    pd.DataFrame({
        "x_m": x, "radius_m": gas.radius, "area_ratio": gas.area_ratio, "mach": gas.mach, "gamma": gas.gamma,
        "pressure_Pa": f["pressure"], "T_ideal_K": f["temperature"], "T_aw_K": gas.adiabatic_wall_temperature,
        "h_g_700K_W_m2K": gas.h(700.0), "q_700K_W_m2": q,
    }).to_csv(results_dir() / "rocket_r1_contour.csv", index=False, float_format="%.6g")

    ex = comb.state("exit")
    got = {k: float(v[0]) for k, v in flow.at_area_ratio(comb.performance.expansion_ratio, True).items()}
    i = int(np.argmax(q))
    rad = {}
    for eps in (0.05, 0.10, 0.15, 0.20):
        g = dataclasses.replace(gas, gas_emissivity=eps)
        rad[str(eps)] = {"share_of_flux_in_cylinder": float(g.radiative_flux(700.0)[0] / g.heat_flux(700.0)[0]),
                         "heat_load_increase": g.heat_load(700.0) / gas.heat_load(700.0) - 1}
    out = {
        "performance": dataclasses.asdict(comb.performance), "size": dataclasses.asdict(size),
        "contour": {"x_breaks": contour.breaks, "length": contour.length,
                    "theta_n_deg": float(np.degrees(contour.theta_n)), "theta_e_deg": float(np.degrees(contour.theta_e))},
        "chamber_mach": float(gas.mach[0]),
        "exit_check": {"mach": [got["mach"], ex.mach], "temperature": [got["temperature"], ex.temperature],
                       "pressure": [got["pressure"], ex.pressure],
                       "cf_vacuum": [flow.thrust_coefficient(comb.performance.expansion_ratio, comb.chamber_pressure),
                                     comb.performance.cf_vacuum], "order": "[1D flow, CEA]"},
        "heat_flux_700K": {"max": float(q[i]), "x_max": float(x[i]), "injector": float(q[0]), "exit": float(q[-1])},
        "h_g_max_700K": float(gas.h(700.0)[i]),
        "heat_load": {str(t): gas.heat_load(float(t)) for t in (500, 700, 750, 900)},
        "equilibrium_properties_max_flux": float(HotGas.from_config(cfg, engine=engine, frozen=False).heat_flux(700.0).max()),
        "radiation": rad, "run_record": run_record({"config": "configs/rocket_reference.yaml"}),
    }
    (results_dir() / "rocket_r1_r2_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "run_record"}, indent=1, default=float))

    mm = x * 1e3
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.4), sharex=True, constrained_layout=True)
    axes[0].fill_between(mm, gas.radius * 1e3, color=BLUE, alpha=0.12, lw=0)
    axes[0].plot(mm, gas.radius * 1e3, color=BLUE)
    style(axes[0], ylabel="wall radius (mm)", ylim=(0, 65), title="Reference engine: contour and 1D flow (CEA equilibrium)")
    axes[1].plot(mm, gas.mach, color=ORANGE)
    style(axes[1], ylabel="Mach number (-)")
    axes[2].plot(mm, f["temperature"], color=AQUA)
    style(axes[2], ylabel="ideal gas temperature (K)", xlabel="axial position x (mm), throat at 0")
    save_figure(fig, "rocket_r1_contour")

    fig, (a, b) = plt.subplots(2, 1, figsize=(6.6, 5.2), sharex=True, constrained_layout=True)
    a.plot(mm, gas.h(700.0) / 1e3, color=BLUE)
    style(a, ylabel="$h_g$ (kW/(m$^2$ K))", title="Bartz, frozen CEA transport properties", ylim=(0, None))
    for t, col in ((500, AQUA), (700, BLUE), (900, ORANGE)):
        b.plot(mm, gas.heat_flux(float(t)) / 1e6, color=col, label=f"wall at {t} K")
    style(b, ylabel="heat flux (MW/m$^2$)", xlabel="axial position x (mm), throat at 0", ylim=(0, None))
    b.legend(frameon=False, fontsize=8)
    save_figure(fig, "rocket_r2_heat_flux")


if __name__ == "__main__":
    main()
