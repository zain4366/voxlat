"""Tasks R4 and R5: OpenFOAM runs on GitHub Actions (.github/workflows/rocket-cfd.yml).

  python scripts/rocket_cfd.py matrix                 # job list of the stage selected in configs/rocket_cfd.yaml
  python scripts/rocket_cfd.py write NAME FOLDER      # case files
  python scripts/rocket_cfd.py read FOLDER OUT.json   # results of a finished (or partly finished) case
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from voxlat.rocket.cfd import CellCase, read_results, read_slices, write_case

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rocket_cfd.yaml"


def cases(stage: str = "") -> dict[str, CellCase]:
    """Cases of a stage: a list ``cases`` and/or ``grids``, products of value lists with a name pattern."""
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    st = c["stages"][stage or c["stage"]]
    items = list(st.get("cases", []))
    for g in st.get("grids", []):
        axes = {k: v for k, v in g.items() if k not in ("name", "fixed")}
        for values in itertools.product(*axes.values()):
            d = dict(zip(axes, values, strict=True))
            items.append({"name": g["name"].format(**{k: round(100 * v) if isinstance(v, float) else v for k, v in d.items()}), **g.get("fixed", {}), **d})
    out = {}
    for item in items:
        d = {**st.get("defaults", {}), **item}
        half = d.pop("range", None)  # "lo" and "hi": the Reynolds numbers of the two meshes
        if half:
            d["reynolds"] = st["ranges"][half]
        for k in ("reynolds", "prandtl"):
            if k in d:
                d[k] = tuple(float(v) for v in d[k])
        if d["name"] in out:
            raise ValueError(f"two cases named {d['name']}")
        out[d["name"]] = CellCase(**d)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "matrix":
        print(json.dumps(list(cases())))
    elif cmd == "write":
        print(json.dumps(write_case(cases()[sys.argv[2]], sys.argv[3]), indent=1))
    elif cmd == "read":
        r = read_results(sys.argv[2])
        Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[3]).write_text(json.dumps(r, indent=1), encoding="utf-8")
        cut = read_slices(sys.argv[2])
        if cut:
            np.savez_compressed(Path(sys.argv[3]).with_suffix(".npz"), **cut)
        for q in r["results"]:
            print(q["re_nominal"], f"f {q['f']:.4g} (drift {q['f_drift']:.1e})", {k: [round(v["Nu"], 2) for v in n] for k, n in q["nu"].items()})
    else:
        raise SystemExit(__doc__)
