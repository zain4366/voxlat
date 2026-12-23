"""Task R0: check the VoxLat-R reference engine with NASA CEA and real methane properties.

Needs the optional extra:  pip install -e ".[rocket]"
  python scripts/rocket_r0_reference_check.py        # ~10 s

Outputs
  results/rocket_r0_of_sweep.csv            c*, T_c, Isp, exit area ratio vs mixture ratio
  results/rocket_r0_summary.json            engine size, throat heat flux, heat budget, coolant state
  results/figures/rocket_r0_reference.png   O/F sweep and methane c_p near the pseudo-critical point

The heat-flux numbers are SCOPING estimates: Bartz with frozen CEA transport properties on a
cylinder / 45 deg cone / 15 deg cone shape at a fixed wall temperature. Tasks R1-R3 replace them.
"""

from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from CoolProp.CoolProp import PropsSI  # noqa: E402
from rocketcea.cea_obj_w_units import CEA_Obj  # noqa: E402

from voxlat.geometry import min_cell_size  # noqa: E402
from voxlat.rocket import htd_threshold, load_rocket_config  # noqa: E402
from voxlat.utils import results_dir, run_record, save_figure  # noqa: E402

G0 = 9.80665
T_WALL = 700.0  # K, wall temperature of the scoping heat flux


def cea(cfg):
    return CEA_Obj(
        oxName=cfg.engine.oxidizer, fuelName=cfg.engine.fuel, pressure_units="bar", cstar_units="m/s",
        temperature_units="K", isp_units="sec", specific_heat_units="J/kg-K", viscosity_units="millipoise",
        thermal_cond_units="W/cm-degC",
    )


def performance(c, cfg, mr, frozen=0):
    """Ideal c* (m/s), T_c (K), sea-level Isp (s) and exit area ratio."""
    pc, pa = cfg.engine.chamber_pressure / 1e5, cfg.engine.ambient_pressure / 1e5
    eps = c.get_eps_at_PcOvPe(Pc=pc, MR=mr, PcOvPe=cfg.engine.chamber_pressure / cfg.nozzle.exit_pressure)
    isp = c.estimate_Ambient_Isp(Pc=pc, MR=mr, eps=eps, Pamb=pa, frozen=frozen, frozenAtThroat=frozen)[0]
    return c.get_Cstar(Pc=pc, MR=mr), c.get_Tcomb(Pc=pc, MR=mr), isp, eps


def scoping(c, cfg):
    e, li, co = cfg.engine, cfg.liner, cfg.coolant
    mr, pc = e.mixture_ratio, e.chamber_pressure
    cstar, tc, isp, eps = performance(c, cfg, mr)
    cstar_d = cstar * e.cstar_efficiency
    mdot = e.thrust_sea_level / (isp * e.cstar_efficiency * e.nozzle_efficiency * G0)
    m_fuel = mdot / (1 + mr)
    at = mdot * cstar_d / pc
    rt = math.sqrt(at / math.pi)
    rc, re = rt * math.sqrt(cfg.chamber.contraction_ratio), rt * math.sqrt(eps)

    cp, mu, _, pr = c.get_Throat_Transport(Pc=pc / 1e5, MR=mr, eps=eps, frozen=1)
    mu *= 1e-4  # millipoise -> Pa s
    gam = c.get_Throat_MolWt_gamma(Pc=pc / 1e5, MR=mr, eps=eps)[1]
    t0 = tc * e.cstar_efficiency**2
    f = 1 + (gam - 1) / 2
    sigma = 1 / ((0.5 * T_WALL / t0 * f + 0.5) ** 0.68 * f**0.12)
    h_t = 0.026 / (2 * rt) ** 0.2 * mu**0.2 * cp / pr**0.6 * (pc / cstar_d) ** 0.8 * (2 * rt / (0.941 * rt)) ** 0.1 * sigma
    t_aw = t0 * (1 + pr ** (1 / 3) * (gam - 1) / 2) / f
    q_t = h_t * (t_aw - T_WALL)

    # heat budget with q ~ (A_t/A)^0.9 on cylinder + 45 deg convergence + 15 deg cone
    conv = math.pi / 3 * (rc - rt) * (rc**2 + rc * rt + rt**2)  # volume of a 45 deg cone frustum
    l_cyl = max(cfg.chamber.characteristic_length * at - conv, 0.0) / (math.pi * rc**2)

    def cone(r1, half_angle):
        r = np.linspace(rt, r1, 400)
        return float(np.trapezoid(q_t * (rt / r) ** 1.8 * 2 * np.pi * r, r)) / math.sin(math.radians(half_angle))

    heat = {
        "cylinder": q_t * (rt / rc) ** 1.8 * 2 * math.pi * rc * l_cyl,
        "convergence": cone(rc, 45.0),
        "nozzle": cone(re, 15.0),
    }
    total = sum(heat.values())
    m_cool = m_fuel * co.fuel_fraction
    h_in = PropsSI("H", "T", co.inlet_temperature, "P", co.inlet_pressure, co.fluid)
    t_out = PropsSI("T", "H", h_in + total / m_cool, "P", co.min_outlet_pressure, co.fluid)

    rho_mid = 0.4
    flux_ratio = {}
    for gap in (cfg.jacket.gap.lo, cfg.jacket.gap.hi):
        r_i = rt + li.thickness
        area = math.pi * ((r_i + gap) ** 2 - r_i**2) * (1 - rho_mid)
        flux_ratio[f"gap_{gap * 1e3:.1f}mm"] = q_t / (m_cool / area)
    return {
        "cstar_ideal": cstar, "T_c_ideal": tc, "isp_sl_ideal": isp, "expansion_ratio": eps,
        "isp_sl_delivered": isp * e.cstar_efficiency * e.nozzle_efficiency,
        "mass_flow": mdot, "fuel_flow": m_fuel, "throat_diameter": 2 * rt, "chamber_diameter": 2 * rc,
        "exit_diameter": 2 * re, "cylinder_length_45deg": l_cyl,
        "h_gas_throat": h_t, "T_adiabatic_wall_throat": t_aw, "q_throat_at_700K": q_t,
        "liner_temperature_drop_throat": q_t * li.thickness / li.conductivity,
        "heat_load": heat, "heat_load_total": total, "coolant_outlet_temperature": t_out,
        "flux_ratio_throat_rho0.4": flux_ratio,
        "htd_threshold_channel_AR1.7": htd_threshold(co.inlet_pressure, 6.4e-3 / 2.513e-3),
    }


def methane(cfg):
    out = {}
    for p in cfg.coolant.inlet_pressure_sweep:
        t = np.arange(120.0, 400.0, 0.5)
        cp = np.array([PropsSI("C", "T", x, "P", p, "Methane") for x in t])
        out[p] = (t, cp)
    return out


def min_cell_sizes(cfg):
    """Smallest printable cell size (m) over the density range (Task 1 morphology table)."""
    b = cfg.design_bounds.relative_density
    return {f"{name}_rho{rho:.2f}": min_cell_size(w, rho, cfg=cfg)
            for name, w in (("gyroid", 0.0), ("diamond", 1.0)) for rho in (b.lo, 0.40, b.hi)}


def main():
    cfg = load_rocket_config()
    c = cea(cfg)
    mrs = np.round(np.arange(2.4, 4.01, 0.1), 2)
    rows = []
    for mr in mrs:
        cs, tc, isp, eps = performance(c, cfg, mr)
        rows.append(dict(mixture_ratio=mr, cstar=cs, T_c=tc, isp_sl_equilibrium=isp,
                         isp_sl_frozen=performance(c, cfg, mr, frozen=1)[2], expansion_ratio=eps))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(results_dir() / "rocket_r0_of_sweep.csv", index=False)

    s = scoping(c, cfg)
    s["isp_optimum_mixture_ratio"] = float(df.loc[df.isp_sl_equilibrium.idxmax(), "mixture_ratio"])
    fl = methane(cfg)
    s["pseudocritical_temperature"] = {f"{p / 1e5:.0f}bar": float(t[np.argmax(cp)]) for p, (t, cp) in fl.items()}
    s["cp_peak"] = {f"{p / 1e5:.0f}bar": float(cp.max()) for p, (_, cp) in fl.items()}
    s["min_cell_size"] = min_cell_sizes(cfg)
    s["run_record"] = run_record({"config": "configs/rocket_reference.yaml"})
    (results_dir() / "rocket_r0_summary.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "run_record"}, indent=1, default=float))

    blue, orange, aqua, ink, grid = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#d9d8d4"
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.3), constrained_layout=True)
    a.plot(df.mixture_ratio, df.isp_sl_equilibrium, color=blue, label="equilibrium flow")
    a.plot(df.mixture_ratio, df.isp_sl_frozen, color=orange, ls="--", label="frozen from the throat")
    a.axvline(cfg.engine.mixture_ratio, color=ink, lw=0.9, ls=":")
    a.set(xlabel="mixture ratio O/F", ylabel="ideal sea-level Isp (s)", title="CEA, LOX/CH$_4$, 25 bar", ylim=(254, 281))
    for (p, (t, cp)), col in zip(fl.items(), (orange, blue, aqua), strict=True):
        b.plot(t, cp / 1e3, color=col, label=f"{p / 1e5:.0f} bar")
    b.set(xlabel="temperature (K)", ylabel="methane $c_p$ (kJ/(kg K))", title="Coolant near the pseudo-critical point")
    for ax in (a, b):
        ax.grid(True, color=grid, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    print(save_figure(fig, "rocket_r0_reference"))


if __name__ == "__main__":
    main()
