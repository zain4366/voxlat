"""Friction and heat-transfer closures of the lattice jacket at turbulent Reynolds numbers (Task R4).

Definitions (same as Task 8): D_h = 4 phi / a_sf, pore velocity U_b = U_s / phi, Re = U_b D_h / nu, Darcy friction
factor f = (dp/dx) D_h / (rho U_b^2 / 2), Nu = h_sf D_h / k on the wetted surface.

``TurbulentClosure`` is what the jacket model (Task R6) calls. Two sources:
  "interim"  built from published data, used until the periodic-cell CFD of Task R4 is fitted. f is the skeletal
             Darcy-Forchheimer law with C_F of Gajetti et al. 2025 up to Re_t = 1000, then decays as (Re / Re_t)^-0.2;
             the decay follows the exponents -0.24 to -0.29 measured on sheet cells by Prusack et al. 2024, made slightly
             weaker because it is extrapolated beyond their Re 7,000. Nu is the packed-bed correlation of Gnielinski
             with d_p = 6 (1 - phi) / a_sf. Published TPMS correlations differ from it by factors 0.5 to 3 (``nu_spread``).
  "cfd"      power laws fitted to our own cells, read from ``models/rocket_turbulent_closure.json``. Besides Re, rho and w they
             use the diffusive conductance of the pores: the friction of the blend w = 0.5 departs from its neighbours (lower at
             density 0.25, twice as high at 0.55), and so does this purely geometric number.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from voxlat.closures import empirical as emp
from voxlat.closures.empirical import CorrelationInfo, ValidityBox

__all__ = [
    "CFD_MODEL_FILE", "GAP_MODEL_FILE", "LITERATURE_TURBULENT", "GapCorrection", "TurbulentClosure", "brambati2024_nusselt", "literature_table",
    "bilinear", "pore_conductance", "prusack2024_friction", "prusack2024_nusselt", "surface_area",
]

CFD_MODEL_FILE = "rocket_turbulent_closure.json"
GAP_MODEL_FILE = "rocket_gap_correction.json"
CONDUCTANCE_FILE = "rocket_pore_conductance.json"
RE_TRANSITION, FRICTION_DECAY = 1.0e3, 0.2

# Prusack et al. 2024, Tables 4 and 5 (read from the page images). The table's porosities and D_h do not agree with
# its own A_s and V_f for the 50 mm articles, so Re and f carry an unknown bias of up to about 30 %.
PRUSACK2024 = {
    "gyroid": {"f": (13.6, -0.24), "nu": 0.267, "re_max": 7000.0},
    "diamond": {"f": (12.2, -0.27), "nu": 0.273, "re_max": 7000.0},
    "diamond_75mm": {"f": (22.5, -0.29), "nu": 0.224, "re_max": 3000.0},
}

_AIR = (0.7, 0.72)
_PRUSACK = dict(
    citation="Prusack, Jentz, Moreira, Nellis, Anderson, Woolstenhulme & Jesse (2024), INL/JOU-24-76086", doi="OSTI 2396699",
    tpms="gyroid, diamond (sheet), 5 to 7 mm hydraulic diameter, printed polymer", method="experiment, volumetric heating",
    fluid="air", re_definition="U_b D_h / nu", access="full text",
)
LITERATURE_TURBULENT: dict[str, CorrelationInfo] = {
    c.key: c
    for c in (
        CorrelationInfo(
            key="prusack2024_f", quantity="f", formula="G: 13.6 Re^-0.24; D: 12.2 Re^-0.27; D (75 mm): 22.5 Re^-0.29",
            validity=ValidityBox(re=(500, 7000), topologies=("gyroid", "diamond")), implemented=True,
            notes="entrance and exit losses subtracted; printed roughness included", **_PRUSACK),
        CorrelationInfo(
            key="prusack2024_nu", quantity="Nu", formula="G: 0.267, D: 0.273, D (75 mm): 0.224, times Re^0.8 Pr^0.4 (+-20 %)",
            validity=ValidityBox(re=(500, 7000), pr=_AIR, topologies=("gyroid", "diamond")), implemented=True,
            notes="Pr exponent assumed, not measured; about twice the values of Reynolds et al. 2023", **_PRUSACK),
        CorrelationInfo(
            key="brambati2024_nu", quantity="Nu", citation="Brambati, Guilizzoni & Foletti (2024), Appl. Therm. Eng. 242:122492",
            doi="10.1016/j.applthermaleng.2024.122492", tpms="gyroid, primitive, diamond (sheet)", method="conjugate RANS",
            fluid="air to water", re_definition="U_b D_p / nu", formula="0.0964 Re^0.7136 Pr^0.4 (+-20 %)",
            validity=ValidityBox(re=(5000, 50000), porosity=(0.7, 0.9), pr=(0.7, 7.0), topologies=("gyroid", "diamond")),
            implemented=True, access="full text (Task 8)", notes="thin sheets, more open than our cells"),
        CorrelationInfo(
            key="reynolds2023_nu", quantity="Nu", citation="Reynolds, Fee, Morison & Holland (2023), Int. J. Heat Mass Transf.",
            doi="", tpms="gyroid (sheet)", method="experiment, water-air exchanger", fluid="air", re_definition="U_b D_h / nu",
            formula="0.49 Re^0.62 Pr^0.4", validity=ValidityBox(re=(100, 2500), pr=_AIR, topologies=("gyroid",)),
            implemented=True, access="quoted by Brambati et al. 2024", notes="voxlat.closures.empirical.nusselt_reynolds2023"),
        CorrelationInfo(
            key="gajetti2025_f", quantity="f", citation="Gajetti, Boccardo, Savoldi & Marocco (2025), IJHMT 252:127439",
            doi="10.1016/j.ijheatmasstransfer.2025.127439", tpms="gyroid, diamond (skeletal)", method="CFD, periodic cell",
            fluid="water", re_definition="U_b D_h / nu", formula="Darcy-Forchheimer with K, C_F(phi)",
            validity=ValidityBox(re=(0.3, 100), porosity=(0.30, 0.60), topologies=("gyroid", "diamond")), implemented=True,
            access="full text (Task 8)", notes="our cell type; laminar, so an upper bound of the turbulent f"),
        CorrelationInfo(
            key="balderrama2025_cfd", quantity="dp, T", citation="Balderrama Prieto et al. (2025), INL/JOU-25-85402",
            doi="OSTI 3011703", tpms="gyroid (sheet), porosity 0.37", method="RANS against experiment", fluid="air",
            re_definition="U_b D_h / nu", formula="no correlation",
            validity=ValidityBox(topologies=("gyroid",)), implemented=False, access="full text",
            notes="k-omega SST steady within about 12 % of the measured pressure drop, better than k-epsilon"),
        CorrelationInfo(
            key="xu2026", quantity="f, Nu", citation="Xu, Rao & Yeranee (2026), Int. J. Therm. Sci. 220:110334", doi="",
            tpms="gyroid, diamond channels", method="experiment and CFD", fluid="air", re_definition="not read",
            formula="not read", validity=ValidityBox(re=(9000, 33400), topologies=("gyroid", "diamond")), implemented=False,
            access="search listing only", notes="closest Re range; paywalled"),
    )
}


def literature_table() -> Any:
    """The turbulent rows as a DataFrame (extends ``voxlat.closures.empirical.literature_table``)."""
    import pandas as pd

    return pd.DataFrame([c.as_row() for c in LITERATURE_TURBULENT.values()])


def prusack2024_friction(re: Any, tpms: str = "gyroid") -> Any:
    a, b = PRUSACK2024[tpms]["f"]
    return a * np.asarray(re, dtype=float) ** b


def prusack2024_nusselt(re: Any, pr: Any, tpms: str = "gyroid") -> Any:
    return PRUSACK2024[tpms]["nu"] * np.asarray(re, dtype=float) ** 0.8 * np.asarray(pr, dtype=float) ** 0.4


def brambati2024_nusselt(re: Any, pr: Any) -> Any:
    return 0.0964 * np.asarray(re, dtype=float) ** 0.7136 * np.asarray(pr, dtype=float) ** 0.4


@lru_cache(maxsize=1)
def _area_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from voxlat.geometry.tpms import load_morphology_table

    t = load_morphology_table()
    return np.asarray(t.w, float), np.asarray(t.rho, float), np.asarray(t.data["a_sf_L"], float)


def bilinear(table: tuple[np.ndarray, np.ndarray, np.ndarray], w: Any, rho: Any) -> np.ndarray:
    """Bilinear lookup on (w, rho), clipped to the table."""
    gw, gr, v = table
    w, rho = np.broadcast_arrays(np.asarray(w, float), np.asarray(rho, float))
    i = np.clip(np.searchsorted(gw, w, side="right") - 1, 0, len(gw) - 2)
    j = np.clip(np.searchsorted(gr, rho, side="right") - 1, 0, len(gr) - 2)
    a = np.clip((w - gw[i]) / (gw[i + 1] - gw[i]), 0, 1)
    b = np.clip((rho - gr[j]) / (gr[j + 1] - gr[j]), 0, 1)
    return (1 - a) * ((1 - b) * v[i, j] + b * v[i, j + 1]) + a * ((1 - b) * v[i + 1, j] + b * v[i + 1, j + 1])


def surface_area(rho: Any, w: Any) -> np.ndarray:
    """Wetted area per total volume times the cell size (dimensionless), network cells."""
    return bilinear(_area_table(), w, rho)


@lru_cache(maxsize=1)
def _conductance_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from voxlat.utils.paths import models_dir

    d = json.loads((models_dir() / CONDUCTANCE_FILE).read_text(encoding="utf-8"))  # scripts/rocket_r4_conductance.py
    return np.array(d["w"]), np.array(d["rho"]), np.array(d["D"])


def pore_conductance(rho: Any, w: Any) -> np.ndarray:
    """Effective over free diffusivity of the pore space per porosity (1 / tortuosity), network cells."""
    return bilinear(_conductance_table(), w, rho)


@dataclass(frozen=True)
class TurbulentClosure:
    """f(Re, rho, w) and Nu(Re, Pr, rho, w). The multipliers carry the uncertainty studies of Tasks R6 to R8."""

    source: str = "interim"
    friction_multiplier: float = 1.0
    nusselt_multiplier: float = 1.0
    coefficients: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.source not in ("interim", "cfd"):
            raise ValueError("source must be 'interim' or 'cfd'")
        if self.source == "cfd" and self.coefficients is None:
            raise ValueError("source 'cfd' needs coefficients; use TurbulentClosure.load()")

    @classmethod
    def load(cls, path: str | Path | None = None, **kw: Any) -> TurbulentClosure:
        """The CFD fit if its file exists, otherwise the interim closure."""
        from voxlat.utils.paths import models_dir

        path = Path(path) if path else models_dir() / CFD_MODEL_FILE
        if not path.exists():
            return cls(**kw)
        return cls(source="cfd", coefficients=json.loads(path.read_text(encoding="utf-8")), **kw)

    def friction(self, re: Any, rho: Any, w: Any) -> np.ndarray:
        re, rho, w = (np.asarray(v, dtype=float) for v in (re, rho, w))
        if self.source == "cfd":
            return self.friction_multiplier * self._power_law("f", re, None, rho, w)
        phi, area = 1.0 - rho, surface_area(rho, w)
        dh = 4 * phi / area
        lg, ld = (np.log(emp.gajetti2025_permeability(phi, t)) for t in ("gyroid", "diamond"))
        permeability = np.exp((1 - w) * lg + w * ld)
        cf = emp.forchheimer_coefficient(phi, w, on_extrapolation="ignore")
        f = emp.friction_factor(re, phi, dh, permeability, cf)
        return self.friction_multiplier * f * np.maximum(re / RE_TRANSITION, 1.0) ** -FRICTION_DECAY

    def nusselt(self, re: Any, pr: Any, rho: Any, w: Any) -> np.ndarray:
        re, pr, rho, w = (np.asarray(v, dtype=float) for v in (re, pr, rho, w))
        if self.source == "cfd":
            return self.nusselt_multiplier * self._power_law("Nu", re, pr, rho, w)
        ratio = 1.5 * rho / (1.0 - rho)  # d_p / D_h
        nu_p = emp.nusselt_gnielinski_packed_bed(re * ratio, pr, 1.0 - rho, on_extrapolation="ignore")
        return self.nusselt_multiplier * nu_p / ratio

    def _power_law(self, key: str, re: np.ndarray, pr: np.ndarray | None, rho: np.ndarray, w: np.ndarray) -> np.ndarray:
        """ln y = c0 + c1 w + c2 (rho - 0.4) + c3 ln(D / 0.69) + (n0 + n1 w) ln(Re / 1e4) [+ m ln Pr], D = pore_conductance"""
        c = self.coefficients[key]  # type: ignore[index]
        r = rho - 0.4
        y = c["c"][0] + c["c"][1] * w + c["c"][2] * r + c["c"][3] * np.log(pore_conductance(rho, w) / 0.69) + (c["n"][0] + c["n"][1] * w) * np.log(re / 1e4)
        return np.exp(y if pr is None else y + c["m"] * np.log(pr))


@dataclass(frozen=True)
class GapCorrection:
    """Effect of a gap that is only N cells high (Task R5), relative to the bulk closures:

    friction and Nusselt number of the lattice times 1 + w (c0 + c1 r) + (c2 + c3 r) / N, r = rho - 0.4. The offset with w is there because
    diamond strips stay 20 to 50 % above the periodic cell up to N = 4, which the planned form 1 + b / N cannot show (errors of all forms: results/rocket_r5_fit.json);
    heat transfer at the bare wall ``wall_ratio`` times the lattice value; transverse dispersion constant ``dispersion``.
    The defaults (no correction, wall like lattice, dispersion constant of packed beds) are assumptions."""

    friction: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    nusselt: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    wall_ratio: float = 1.0
    dispersion: float = 0.10
    n_min: float = 0.75  # smallest N of the data, held below

    @classmethod
    def load(cls, path: str | Path | None = None) -> GapCorrection:
        """The fit of Task R5 if its file exists, otherwise the assumptions."""
        from voxlat.utils.paths import models_dir

        path = Path(path) if path else models_dir() / GAP_MODEL_FILE
        if not path.exists():
            return cls()
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(friction=tuple(d["friction"]), nusselt=tuple(d["nusselt"]), wall_ratio=d["wall_ratio"], dispersion=d["dispersion"])

    @staticmethod
    def features(n: Any, rho: Any, w: Any) -> np.ndarray:
        """Columns w, w r, 1 / N, r / N."""
        n, rho, w = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (n, rho, w)))
        return np.stack([w, w * (rho - 0.4), 1 / n, (rho - 0.4) / n], axis=-1)

    def factor(self, key: str, n: Any, re: Any, rho: Any, w: Any) -> np.ndarray:
        """Multiplier of the bulk ``friction`` or ``nusselt`` (no dependence on ``re`` found between 3e3 and 3e4)."""
        n = np.broadcast_arrays(np.maximum(np.asarray(n, dtype=float), self.n_min), np.asarray(re, dtype=float))[0]
        return np.maximum(1 + self.features(n, rho, w) @ np.asarray(getattr(self, key), dtype=float), 0.2)
