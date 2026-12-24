"""Multi-objective optimization of the cooling jacket (Tasks R7 and R8).

Minimize peak hot-wall temperature, coolant pressure drop and jacket mass subject to the constraints of
``JacketResult.constraints``. Every design family is a map from the unit cube to a design of the fast model:

  graded      rho, w, L, h graded along the wall (this work)
  c1_channels optimized milled channels: rib and height graded, number of channels
  c2_gyroid   uniform gyroid: rho, L, h
  c3_density  one TPMS type (gyroid or diamond) with graded density, constant L and h

Methods: scrambled Sobol, NSGA-II (pymoo), qLogNEHVI (BoTorch) with one GP for the largest constraint value. One evaluation
takes 0.2 to 0.3 s, so all proposals are evaluated and counted.
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from voxlat.optimize.hypervolume import hypervolume, pareto_mask
from voxlat.rocket.closures import TurbulentClosure
from voxlat.rocket.config import load_rocket_config
from voxlat.rocket.lattice_jacket import ChannelDesign, ChannelJacket, JacketOptions, JacketResult, LatticeDesign, LatticeJacket

__all__ = ["FAMILIES", "OBJECTIVES", "Family", "RocketProblem", "evaluate_design", "knee_index", "normalize", "run_nsga2",
           "run_qnehvi", "run_sobol"]

OBJECTIVES = ("max_hot_wall_temperature", "pressure_drop", "mass")
# fixed normalization shared by all methods and families: T (K), log10 of dp (Pa), mass (kg); reference point (1, 1, 1)
LOW, HIGH = np.array([450.0, 4.5, 1.2]), np.array([750.0, 6.5, 2.6])


def normalize(f: Any) -> np.ndarray:
    """(T, dp, mass) in SI units to the scaled minimization objectives."""
    f = np.array(f, dtype=float)
    f[..., 1] = np.log10(np.maximum(f[..., 1], 1.0))
    return (f - LOW) / (HIGH - LOW)


@dataclass(frozen=True)
class Family:
    name: str
    blocks: tuple[tuple[str, int], ...]  # (field, number of control values)
    kind: str = "lattice"
    fixed: tuple[tuple[str, float], ...] = ()

    @property
    def n_var(self) -> int:
        return sum(n for _, n in self.blocks)

    def bounds(self, field: str) -> tuple[float, float]:
        cfg = load_rocket_config()
        b = cfg.design_bounds
        return {
            "rho": (b.relative_density.lo, b.relative_density.hi), "w": (b.blend_w.lo, b.blend_w.hi), "tpms": (0.0, 1.0),
            "cell_size": (b.cell_size.lo, b.cell_size.hi),
            "gap": (cfg.jacket.gap.lo, cfg.jacket.gap.hi) if self.kind == "lattice" else (0.0005, cfg.jacket.gap.hi),
            "rib": (cfg.manufacturing.min_wall_thickness, 0.0025), "channels": (30.0, 140.0),
        }[field]

    def design(self, x: Any) -> Any:
        """Unit vector to a LatticeDesign or ChannelDesign."""
        x = np.clip(np.asarray(x, dtype=float), 0, 1)
        if x.shape != (self.n_var,):
            raise ValueError(f"{self.name} needs {self.n_var} variables, got {x.shape}")
        out: dict[str, Any] = dict(self.fixed)
        k = 0
        for field, n in self.blocks:
            lo, hi = self.bounds(field)
            v = lo + (hi - lo) * x[k:k + n]
            k += n
            if field == "tpms":  # one type for the whole jacket
                out["w"] = float(v[0] >= 0.5)
            elif field == "channels":
                out[field] = int(round(float(v[0])))
            else:
                out[field] = tuple(float(a) for a in v) if n > 1 else float(v[0])
        return ChannelDesign(**out) if self.kind == "channels" else LatticeDesign(**out)


FAMILIES = {f.name: f for f in (
    Family("graded", (("rho", 6), ("w", 4), ("cell_size", 5), ("gap", 5))),
    Family("c1_channels", (("rib", 5), ("gap", 5), ("channels", 1)), kind="channels"),
    Family("c2_gyroid", (("rho", 1), ("cell_size", 1), ("gap", 1)), fixed=(("w", 0.0),)),
    Family("c3_density", (("rho", 6), ("tpms", 1), ("cell_size", 1), ("gap", 1))),
)}


@lru_cache(maxsize=8)
def _model(kind: str, options: JacketOptions, multipliers: tuple[float, float]) -> LatticeJacket:
    cls = ChannelJacket if kind == "channels" else LatticeJacket
    closure = TurbulentClosure.load(friction_multiplier=multipliers[0], nusselt_multiplier=multipliers[1])
    return cls(options=options, closure=closure)


def evaluate_design(design: Any, *, options: JacketOptions | None = None, flow: float = 1.0,
                    multipliers: tuple[float, float] = (1.0, 1.0), model: LatticeJacket | None = None) -> JacketResult:
    """Fast model for either design type. ``flow`` scales the coolant flow, ``multipliers`` scale (f, Nu) of the lattice."""
    kind = "channels" if isinstance(design, ChannelDesign) else "lattice"
    m = model or _model(kind, options or JacketOptions(stations=101), multipliers)
    return m.evaluate(design, mass_flow=flow * m.mass_flow)


@lru_cache(maxsize=4)
def _load_model(path: str) -> LatticeJacket:
    return pickle.loads(Path(path).read_bytes())


def _record_batch(family: str, X: np.ndarray, kw: dict[str, Any], path: str) -> list[dict[str, Any]]:
    """Worker side. The model comes from a file written by the parent: CEA uses shared scratch files, so several
    processes must not run it at the same time."""
    model = _load_model(path)
    return [_record(family, x, {**kw, "model": model}) for x in X]


def _record(family: str, x: np.ndarray, kw: dict[str, Any]) -> dict[str, Any]:
    r = evaluate_design(FAMILIES[family].design(x), **kw)
    g = max(r.constraints.values()) if r.converged else 1.0
    return {**{k: v for k, v in r.summary().items() if k != "feasible"}, "g_max": float(g), "converged": r.converged,
            "active": max(r.constraints, key=r.constraints.get), **{f"x{i:02d}": float(v) for i, v in enumerate(x)}}


class RocketProblem:
    """Evaluates unit-cube designs of one family in parallel and keeps every record."""

    def __init__(self, family: str = "graded", *, n_jobs: int = 1, **evaluate_options: Any) -> None:
        self.family, self.n_jobs, self.kw = FAMILIES[family], n_jobs, evaluate_options
        self.n_var = self.family.n_var
        self.records: list[dict[str, Any]] = []
        self._file: Path | None = None

    def evaluate(self, X: Any, **tag: Any) -> pd.DataFrame:
        X = np.clip(np.atleast_2d(np.asarray(X, dtype=float)), 0, 1)
        if self.n_jobs == 1 or len(X) < 4:
            new = [_record(self.family.name, x, self.kw) for x in X]
        else:
            from joblib import Parallel, delayed

            if self._file is None:
                m = _model(self.family.kind, self.kw.get("options") or JacketOptions(stations=101), self.kw.get("multipliers", (1.0, 1.0)))
                self._dir = tempfile.TemporaryDirectory(prefix="voxlat_", ignore_cleanup_errors=True)
                self._file = Path(self._dir.name) / "model.pkl"
                self._file.write_bytes(pickle.dumps(m))
            parts = np.array_split(X, min(len(X), 3 * self.n_jobs))
            done = Parallel(n_jobs=self.n_jobs)(delayed(_record_batch)(self.family.name, part, self.kw, str(self._file)) for part in parts)
            new = [r for part in done for r in part]
        for r in new:
            r.update(tag, family=self.family.name, eval=len(self.records))
            self.records.append(r)
        return pd.DataFrame(new)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def anchors(self) -> np.ndarray:
        """Uniform designs: the centre, low/high density-type variables, small/large sizes."""
        rows = [np.full(self.n_var, 0.5)]
        first = self.family.blocks[0][1]
        for a in (0.2, 0.8):
            for b in (0.2, 0.8):
                x = np.full(self.n_var, b)
                x[:first] = a
                rows.append(x)
        return np.array(rows)


def objectives(t: pd.DataFrame) -> np.ndarray:
    return normalize(t[list(OBJECTIVES)].to_numpy(float))


def feasible(t: pd.DataFrame) -> np.ndarray:
    return (t.g_max.to_numpy(float) <= 1e-9) & t.converged.to_numpy(bool)


def front(t: pd.DataFrame) -> pd.DataFrame:
    """Feasible non-dominated rows."""
    t = t[feasible(t)]
    return t[pareto_mask(objectives(t))] if len(t) else t


def hypervolume_of(t: pd.DataFrame) -> float:
    f = front(t)
    return float(hypervolume(objectives(f), np.ones(3))) if len(f) else 0.0


def knee_index(f: np.ndarray) -> int:
    """Row of a front (scaled objectives) closest to the ideal point after rescaling the front to the unit cube."""
    span = np.ptp(f, axis=0)
    return int(np.argmin(np.linalg.norm((f - f.min(axis=0)) / np.where(span > 0, span, 1.0), axis=1)))


# ---------------------------------------------------------------------------------------------------------------- methods
def _sobol(d: int, n: int, seed: int) -> np.ndarray:
    from scipy.stats import qmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return qmc.Sobol(d, scramble=True, seed=seed).random(n)


def run_sobol(problem: RocketProblem, budget: int, *, seed: int = 0) -> RocketProblem:
    X = np.vstack([problem.anchors(), _sobol(problem.n_var, budget, seed)])[:budget]
    problem.evaluate(X, method="sobol", seed=seed)
    return problem


def run_nsga2(problem: RocketProblem, *, pop_size: int = 60, n_gen: int = 40, seed: int = 0,
              callback: Callable[[int], None] | None = None) -> RocketProblem:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class P(Problem):
        def __init__(self) -> None:
            super().__init__(n_var=problem.n_var, n_obj=3, n_ieq_constr=1, xl=0.0, xu=1.0)
            self.gen = 0

        def _evaluate(self, X: Any, out: dict[str, Any], *a: Any, **k: Any) -> None:
            t = problem.evaluate(X, method="nsga2", seed=seed, generation=self.gen)
            self.gen += 1
            out["F"], out["G"] = objectives(t), t[["g_max"]].to_numpy(float)
            if callback:
                callback(self.gen)

    start = np.vstack([problem.anchors(), _sobol(problem.n_var, pop_size, seed)])[:pop_size]
    minimize(P(), NSGA2(pop_size=pop_size, sampling=start), ("n_gen", n_gen), seed=seed, verbose=False)
    return problem


def run_qnehvi(problem: RocketProblem, budget: int = 200, *, n_init: int = 40, q: int = 4, seed: int = 0,
               pool_size: int = 768) -> RocketProblem:
    """Constrained qLogNEHVI on a discrete pool: Sobol points and perturbations of the current front."""
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms import Standardize
    from gpytorch.mlls import SumMarginalLogLikelihood

    torch.manual_seed(seed)
    rng, d = np.random.default_rng(seed), problem.n_var
    X0 = np.vstack([problem.anchors(), _sobol(d, n_init, seed)])[:n_init]
    problem.evaluate(X0, method="qnehvi", seed=seed)
    cols = [f"x{i:02d}" for i in range(d)]
    tk = {"dtype": torch.double}
    it = 0
    while len(problem.records) < budget:
        it += 1
        t = problem.table()
        X, F, g = t[cols].to_numpy(float), objectives(t), np.clip(t.g_max.to_numpy(float), -1.0, 2.0)
        Xt = torch.tensor(X, **tk)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ModelListGP(*(SingleTaskGP(Xt, torch.tensor(y, **tk)[:, None], outcome_transform=Standardize(m=1))
                                  for y in (*(-F.T), g)))
            fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
            ok = feasible(t)
            centres = X[ok][pareto_mask(F[ok])] if ok.any() else X[np.argsort(g)[:5]]
            n_loc = pool_size * 3 // 4
            step = rng.choice([0.02, 0.05, 0.1, 0.2], (n_loc, 1)) * rng.standard_normal((n_loc, d))
            local = centres[rng.integers(len(centres), size=n_loc)] + step * (rng.random((n_loc, d)) < min(1.0, 8 / d))
            pool = np.clip(np.vstack([_sobol(d, pool_size - n_loc, seed * 1000 + it), local]), 0, 1)
            chosen: list[np.ndarray] = []
            acq = qLogNoisyExpectedHypervolumeImprovement(
                model=model, ref_point=[-1.0, -1.0, -1.0], X_baseline=Xt, prune_baseline=True, cache_root=False,
                sampler=_sampler(64, seed + it), objective=IdentityMCMultiOutputObjective(outcomes=[0, 1, 2]),
                constraints=[lambda Z: Z[..., 3]])
            for _ in range(min(q, budget - len(problem.records))):
                with torch.no_grad():
                    s = np.concatenate([acq(torch.tensor(pool[i:i + 32], **tk)[:, None, :]).numpy() for i in range(0, len(pool), 32)])
                k = int(np.argmax(s))
                chosen.append(pool[k])
                acq.set_X_pending(torch.tensor(np.array(chosen), **tk))
                pool = np.delete(pool, k, axis=0)
        problem.evaluate(np.array(chosen), method="qnehvi", seed=seed, generation=it)
    return problem


def _sampler(n: int, seed: int) -> Any:
    import torch
    from botorch.sampling.normal import SobolQMCNormalSampler

    return SobolQMCNormalSampler(sample_shape=torch.Size([n]), seed=seed)


def save_design(path: str | Path, family: str, x: Any, *, options: JacketOptions | None = None, **extra: Any) -> dict[str, Any]:
    """Design JSON: control values, fields along the wall and results; the input of the geometry export (Task R9)."""
    d = FAMILIES[family].design(x)
    o = JacketOptions() if options is None else dataclasses.replace(options, stations=JacketOptions().stations)
    r = evaluate_design(d, options=o)
    out = {"family": family, "x_unit": [float(v) for v in np.asarray(x)], "design": dataclasses.asdict(d), "results": r.summary(),
           "constraints": r.constraints, "axial_position_m": r.x.tolist(), "fields": {k: v.tolist() for k, v in r.fields.items()},
           "closure": TurbulentClosure.load().source, "property_exponents": list(o.exponents), **extra}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out
