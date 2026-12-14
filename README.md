# VoxLat

**Vox**el-based design of graded TPMS **lat**tice cooling jackets.

VoxLat is an open-source, CPU-only Python pipeline for designing additively manufactured, spatially graded
triply periodic minimal surface (TPMS) lattices for liquid cooling jackets. Its demonstrator is the jacket
around the stator of a 15 kW inrunner permanent-magnet motor (6 mm gap, 770 W into the jacket), filled with a
graded gyroid / Schwarz diamond lattice that cools the motor and carries its loads.

```
TPMS geometry → periodic voxel homogenization (conduction, elasticity, Stokes permeability)
  → finite-gap corrections → closure surrogates → homogenized jacket model
  → multi-objective optimization (NSGA-II, qNEHVI) → printable geometry export (PicoGK)
```

This repository contains the code and data behind the paper

> Z. ul Abiden, A.M. Bukhari, *Finite-gap Corrections for Homogenized TPMS Lattices and the Multi-objective
> Design of a Graded Cooling Jacket for an Electric Motor* (submitted).

Every figure and table of the paper can be regenerated from the committed data with one command
(see [Reproduce the paper](#reproduce-the-paper)).

## Main results

- **Finite-gap error.** With one to three cells across a bounded gap, bulk (periodic) closures over-predict the
  in-plane permeability of gyroid and diamond lattices by 23–40% at N = 1 and 7–10% at N = 3. The deficit scales
  as 1/N; the correction `K_t = K_bulk (1 − a_K / N)` reduces the cross-validated error from 12.9 to 0.4 pp.
- **Graded vs. baseline jackets.** At equal pump power, the optimized graded lattice lowers the thermal resistance
  by 14.6% vs. circumferential channels, 10.1% vs. the best uniform gyroid and 3.3% vs. density-only grading.
  Changing the manifolds (axial slots → end rings) matters more than any lattice grading.
- **Optimizers.** Batch Bayesian optimization (qNEHVI) reaches the NSGA-II hypervolume with about 7× fewer
  model evaluations.

## Repository layout

```
voxlat/
├── src/voxlat/            # the Python package
│   ├── geometry/          # TPMS level sets, voxelization, geometry metrics, manufacturability
│   ├── homogenization/    # k_eff, C_eff, Stokes permeability K, finite-gap strips and correction
│   ├── closures/          # closure dataset + literature correlations (Forchheimer, interstitial h)
│   ├── surrogates/        # GP / deep-ensemble / 3D-CNN closure models
│   ├── device/            # homogenized jacket model + baselines (channels, uniform, density-graded)
│   ├── optimize/          # grading fields, NSGA-II / qNEHVI / Sobol studies
│   ├── export/            # PicoGK geometry export (C# implicit + Python checks)
│   └── utils/             # config, seeding, logging, run records, figures
├── configs/reference.yaml # the reference problem (every number, SI units)
├── scripts/               # one script per study; scripts/experiments/ = one script per paper figure/table
├── tests/                 # pytest verification tests (analytic and published benchmarks)
├── data/                  # closure dataset (closures.parquet) and finite-gap data (finite_gap.csv)
├── models/                # trained surrogates and the finite-gap correction coefficients
├── results/               # figures (300 dpi), tables, optimization archives, designs, exported geometry
├── requirements/          # pinned lock files (Windows / Linux)
└── STATUS.md              # detailed development log with every intermediate number
```

## Install

Python 3.11–3.13 (64-bit).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
pip install -e .                     # core: homogenization, closures, device model
pip install -e ".[ml,opt]"           # + PyTorch, pymoo, BoTorch (surrogate CNN, NSGA-II, qNEHVI)
pip install -e ".[amg]"              # optional: pyamg preconditioner (faster homogenization solves)
```

For an exact environment use the lock file for your platform:

```bash
pip install -r requirements/lock-linux-py3.12.txt      # or requirements/lock-windows-py3.13.txt
pip install -e . --no-deps
```

## Run the tests

```bash
pytest -m "not slow"     # ~5 min
pytest                   # all verification tests, including the long ones
```

## Quick start

```python
from voxlat.geometry import TPMSParams, voxelize, check_manufacturable
from voxlat.homogenization import extrapolated_permeability_tpms, FiniteGapCorrection
from voxlat.surrogates import ClosureModel
from voxlat.device import evaluate

p = TPMSParams(w=0.0, rho=0.35)               # w: 0 = gyroid ... 1 = diamond; rho: solid fraction
cell = voxelize(p, n=48)                      # periodic bool voxel cell, True = solid
check_manufacturable(p, L=4e-3).ok            # min wall, pore throat, connectivity

K = extrapolated_permeability_tpms(p)         # Stokes permeability (units of L^2), ~15 s
corr = FiniteGapCorrection.load()             # 1/N finite-gap correction
f = corr.factor("K_t", N=6e-3 / 4e-3, w=0.0, rho=0.35)

cm = ClosureModel.load("gp")                  # all closures in milliseconds
out = cm.predict((0.0, 0.35, 1.0), L=4e-3)

res = evaluate(rho=0.35, w=0.0, L=4e-3)       # whole jacket at 3 L/min, < 1 s
res["thermal_resistance"], res["pump_power"], res["mass"]
```

Every solver documents its governing equations and boundary conditions in its docstring, and every physics
module has pytest verification tests against analytic or published solutions.

## Reproduce the paper

Every figure and table of the paper has its own script in `scripts/experiments/`; `catalog.py` lists the output
file, caption, producing script, inputs and runtime of each.

| command | what it does | time |
|---|---|---|
| `python scripts/experiments/run_all.py --replot` | re-plots and re-tabulates every figure and table from the committed `data/`, `results/` and `models/` | ~10 min |
| `python scripts/experiments/run_all.py --quick` | runs every producer at plumbing size in a temporary copy of the repo | ~10–15 min |
| `python scripts/experiments/run_all.py` | full recomputation from scratch, in dependency order | ~14 h + ~75 CPU-h for the optimization study |

```bash
python scripts/experiments/run_all.py --list               # all items and their producers
python scripts/experiments/run_all.py --only F20 T07       # one figure/table (+ its upstream steps)
python scripts/experiments/check_consistency.py            # audit committed data against the quoted numbers
```

Outputs: `results/figures/*.png`, `results/tables/T0x_*.csv/.md`, and `results/figure_gallery.pdf`
(every figure and table with captions; the supplementary material of the paper). The manufacturable slot-manifold
optimum used in the paper is `results/designs/task12_slots_best_at_cap_gyroid.json`.

The long studies can also be run step by step:

```bash
python scripts/build_dataset.py --n-jobs 4                                  # closure dataset (~7 h)
python scripts/task6_train_surrogates.py                                    # surrogates (~7 min)
python scripts/task7_finite_gap.py --suite all --n-jobs 2                   # finite-gap strips (~1.5 h)
python scripts/task7_fit_discrepancy.py                                     # 1/N correction
python scripts/task10_baselines.py                                          # baselines B1–B3 (~3 min)
python scripts/task11_optimize.py --layout slots end_rings --method nsga2 qnehvi sobol \
       --seeds 0 1 2 3 4 --parallel 4 --skip-done                           # optimization study
python scripts/task11_analysis.py                                           # fronts, tables, designs
```

## Geometry export (PicoGK)

`voxlat.export` turns a design JSON into a printable jacket: the graded TPMS is evaluated in C# as a
[PicoGK](https://github.com/leap71/PicoGK) implicit, clipped to the gap and joined with sleeve, outer wall, end
caps and ports; Python then checks the voxel masks (minimum wall, pore throat, inlet-to-outlet connectivity,
trapped pockets). Requires Windows, the .NET 9 SDK and PicoGK ≥ 1.7.6:

```powershell
pip install -e .[export]
$env:PICOGK = "<folder with PicoGK.dll and picogk.1.7.dll>"
dotnet build src\voxlat\export\dotnet\VoxLat.Export\VoxLat.Export.csproj -c Release "-p:PicoGKDir=$env:PICOGK"
python scripts\task12_export.py selftest
python scripts\task12_export.py build --design results\designs\task12_slots_best_at_cap_gyroid.json --mode sector --picogk-dir $env:PICOGK
```

`python scripts/task12_export.py numpy --angle 30 --voxel 0.05` builds and checks the same sector without .NET.

## Acknowledgments

Geometry export uses [PicoGK](https://github.com/leap71/PicoGK) by LEAP 71 (Apache-2.0).

## License

MIT, see [LICENSE](LICENSE).
