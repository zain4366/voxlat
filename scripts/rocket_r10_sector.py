"""Task R10: conjugate CFD of a jacket design at the throat against the homogenized model.

  python scripts/rocket_r10_sector.py write  DESIGN.json FOLDER [--cells 6 --base 32 --iterations 3000]
  python scripts/rocket_r10_sector.py read   FOLDER OUT.json          # after `bash FOLDER/run.sh` in the OpenFOAM container
  python scripts/rocket_r10_sector.py model  DESIGN.json              # planar model only
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from voxlat.rocket.conjugate import planar_model, read_sector, sector_from_design, write_sector


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["write", "read", "model"])
    ap.add_argument("source")
    ap.add_argument("target", nargs="?")
    for name, default in (("cells", 6), ("base", 32), ("iterations", 3000), ("average", 1000)):
        ap.add_argument(f"--{name}", type=int, default=default)
    ap.add_argument("--phase", type=float, default=0.0)
    ap.add_argument("--yplus", type=float, default=5.0)
    ap.add_argument("--correction", type=float, default=0.33)
    ap.add_argument("--frozen", type=int, default=100, help="first iterations of the coupled run that change only the temperature")
    ap.add_argument("--start-relaxation", type=float, nargs=4, default=(1.0, 0.3, 0.6, 0.5), metavar=("RHO", "P", "U", "H"))
    ap.add_argument("--unheated", action="store_true", help="test of the flow alone")
    ap.add_argument("--heat", type=float, default=1.0, help="factor on the gas-side coefficient; a small one leaves nearly constant properties")
    a = ap.parse_args()
    if a.command == "read":
        out = read_sector(a.source)
        Path(a.target).parent.mkdir(parents=True, exist_ok=True)
        Path(a.target).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print(json.dumps({k: out.get(k) for k in ("per_cell", "pressure_loss", "cells")}, indent=1))
        return
    case = sector_from_design(a.source, cells=a.cells, base=a.base, iterations=a.iterations, average=a.average, phase=a.phase, yplus=a.yplus,
                              correction=a.correction, frozen=a.frozen, start_relaxation=tuple(a.start_relaxation))
    if a.unheated:
        case = replace(case, gas_coefficient=1.0)
    case = replace(case, gas_coefficient=case.gas_coefficient * a.heat)
    print(case)
    if a.command == "model":
        m = planar_model(case)
        for i in range(0, len(m["z"]), 8):
            print({k: float(f"{v[i]:.5g}") for k, v in m.items()})
        return
    t = time.time()
    info = write_sector(case, a.target)
    print(json.dumps({k: info[k] for k in ("mesh", "cells", "mass_flow", "inlet_velocity")}, indent=1, default=float), f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
