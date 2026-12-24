"""Task R11: every figure and table of the rocket extension from the stored CFD results and designs.

  python scripts/rocket_run_all.py              # all steps, about 15 minutes
  python scripts/rocket_run_all.py --quick      # without the slow validation refit and the geometry sections, about 2 minutes
  python scripts/rocket_run_all.py --gallery    # only the list of figures

Not repeated here because they need a cluster or GitHub Actions: the OpenFOAM runs (configs/rocket_cfd.yaml), the optimization
runs (configs/rocket_jobs.yaml), the geometry checks and the PicoGK build. Their results are in the repository.
Writes results/rocket_run_all.json (time and state of every step) and results/figures/ROCKET_GALLERY.md.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "results" / "figures"

# script and arguments, left out with --quick, figures with captions
STEPS = [
    ("rocket_r0_reference_check.py", [], False, {"rocket_r0_reference": "Mixture ratio sweep (NASA CEA) and heat capacity of methane near the pseudo-critical point."}),
    ("rocket_r1_r2_engine.py", [], False, {"rocket_r1_contour": "Contour of the 5 kN reference engine.", "rocket_r2_heat_flux": "Gas-side heat flux (Bartz) along the wall."}),
    ("rocket_r3_validation.py", ["--jobs", "4"], True, {"rocket_r3_validation": "1D channel model against the hot-fire wall temperatures of Haemisch et al. 2019."}),
    ("rocket_r4_closure.py", [], False, {"rocket_r4_closure": "Friction factor and Nusselt number of the periodic cells with the fitted closures."}),
    ("rocket_r5_gap.py", [], False, {"rocket_r5_error_vs_n": "Error of the bulk closures against the number of cells across the gap.", "rocket_r5_slices": "Velocity and temperature near the walls of thin gaps."}),
    ("rocket_r6_jacket.py", [], False, {"rocket_r6_profiles": "Profiles of three lattice jackets along the wall.", "rocket_r6_sensitivity": "Sensitivity of the peak wall temperature."}),
    ("rocket_r7_r8_optimize.py", ["report"], False, {"rocket_r8_fronts_cfd": "Non-dominated designs of the four families.", "rocket_r8_designs_cfd": "Knee designs along the wall."}),
    ("rocket_r7_r8_optimize.py", ["--property-scale", "0.76", "report"], False, {"rocket_r8_fronts_cfd_property76": "The same with the weaker property correction that the conjugate CFD supports for lattices.", "rocket_r8_designs_cfd_property76": "Knee designs with that correction."}),
    ("rocket_r9_export.py", ["figure", "results/rocket_designs/cfd_graded_knee.json", "--name", "final"], True, {"rocket_r9_final": "Printable geometry of the chosen design."}),
    ("rocket_r9_export.py", ["render", "results/rocket_designs/cfd_graded_knee.json", "--name", "final"], True, {"rocket_r9_final_render": "The chosen design with a quarter cut away."}),
    ("rocket_r10_property.py", [], False, {"rocket_r10_wall": "Hot wall at the throat: conjugate CFD against the jacket model."}),
]


def gallery() -> None:
    lines = ["# Figures of the rocket extension", "", "Made by `scripts/rocket_run_all.py`; captions name the task script.", ""]
    for script, args, _, figures in STEPS:
        for name, text in figures.items():
            if (FIGURES / f"{name}.png").exists():
                lines += [f"## {name}", "", f"{text} Script: `scripts/{' '.join([script, *args])}`", "", f"![{name}]({name}.png)", ""]
            else:
                lines += [f"## {name}", "", f"{text} Not made yet.", ""]
    (FIGURES / "ROCKET_GALLERY.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gallery", action="store_true")
    a = ap.parse_args()
    record = []
    for script, args, slow, figures in [] if a.gallery else STEPS:
        if slow and a.quick:
            record.append({"script": script, "state": "left out (--quick)"})
            continue
        t = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        made = [n for n in figures if (FIGURES / f"{n}.png").exists() and (FIGURES / f"{n}.png").stat().st_mtime >= t - 2]
        state = "ok" if r.returncode == 0 and len(made) == len(figures) else "failed" if r.returncode else f"figures missing: {sorted(set(figures) - set(made))}"
        record.append({"script": script, "state": state, "seconds": round(time.time() - t, 1)})
        print(record[-1], flush=True)
        if state != "ok":
            print((r.stderr or r.stdout)[-1500:], flush=True)
    if not a.gallery:
        (ROOT / "results" / "rocket_run_all.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    gallery()
    return int(any(q["state"] not in ("ok", "left out (--quick)") for q in record))


if __name__ == "__main__":
    sys.exit(main())
