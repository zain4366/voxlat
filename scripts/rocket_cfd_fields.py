"""Velocity and temperature of a sector run (Task R10) on a uniform grid, small enough for the repository, for pictures.

  python scripts/rocket_cfd_fields.py CASE_FOLDER OUT.npz [--per-cell 64]     # after FIELDS=1 bash cfd/run_sector.sh ...

OUT.npz: origin, step (m); U (m/s) and T (K) as float16 on (x across the gap, y, z along the flow); fluid and solid masks.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    import pyvista as pv

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("target")
    ap.add_argument("--per-cell", type=int, default=64)
    a = ap.parse_args()
    root = Path(a.folder)
    L = json.loads((root / "case.json").read_text(encoding="utf-8"))["case"]["cell_size"]
    mesh = {}
    for region in ("fluid", "solid"):
        files = sorted(root.rglob(f"VTK/{region}/**/internal.vtu"))
        print(region, files)
        mesh[region] = pv.read(files[-1])
        print(mesh[region].n_cells, mesh[region].bounds, mesh[region].cell_data.keys())
    box = np.array([mesh[r].bounds for r in mesh]).reshape(2, 3, 2)
    low, high = box[..., 0].min(0), box[..., 1].max(0)
    h = L / a.per_cell
    n = np.maximum(np.round((high - low) / h).astype(int), 1)
    grid = pv.ImageData(dimensions=n, spacing=(high - low) / n, origin=low + 0.5 * (high - low) / n)
    out = {"origin": np.array(grid.origin), "step": np.array(grid.spacing)}
    T = np.zeros(n, np.float16)
    for region in mesh:
        m = mesh[region]
        keep = [k for k in ("TMean", "UMean", "T", "U") if k in m.cell_data]
        m = m.copy()
        for k in list(m.cell_data.keys()):
            if k not in keep:
                del m.cell_data[k]
        s = grid.sample(m.cell_data_to_point_data() if region == "fluid" else m)
        inside = np.asarray(s["vtkValidPointMask"]).astype(bool).reshape(n, order="F")
        t = np.asarray(s["TMean" if "TMean" in keep else "T"]).reshape(n, order="F")
        T[inside] = t[inside]
        out[region] = inside
        if region == "fluid":
            u = np.asarray(s["UMean" if "UMean" in keep else "U"])
            u = np.stack([u[:, i].reshape(n, order="F") for i in range(3)], -1) * inside[..., None]
            out["U"] = u.astype(np.float16)
        print(region, inside.mean(), t[inside].min(), t[inside].max())
    out["T"] = T
    Path(a.target).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.target, **out)
    print(n, Path(a.target).stat().st_size / 1e6, "MB", np.abs(out["U"]).max())


if __name__ == "__main__":
    main()
