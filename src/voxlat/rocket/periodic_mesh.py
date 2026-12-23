"""Body-fitted hexahedral mesh of the pore space of a periodic TPMS cell or strip, written as an OpenFOAM polyMesh.

Opposite periodic faces are identical by construction, because all steps work on the torus:

1. castellation: grid cells whose centre is farther than the layer thickness t from the wall; topology repaired until every
   vertex is manifold (fluid and solid parts of its eight cells are both face-connected);
2. the castellated surface is smoothed and projected on the level set phi = 0, which gives the wall points w;
3. every surface quad gets a column of layer cells between w and w + t n (n = wall normal), so the layers are complete and
   normal to the wall; at the corner between lattice and flat wall the column keeps the distance t to both;
4. the other vertices follow from Laplace smoothing.

With ``liner`` the lattice and a wall plate below the strip are meshed too, with the same faces at the wetted surface (conjugate heat
transfer, Task R10): the grid cells that are not fluid, their surface vertices moved to the wall points, plus an extruded plate.

Strip: the box is closed by flat walls "hot" (x = 0) and "cold" (x = height); y and z stay periodic. Periodic faces become
``cyclic`` patch pairs, one pair for every translation that occurs (also diagonal ones at the box edges).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

__all__ = ["HexMesh", "build_mesh", "layer_heights", "split_regions"]

# vertices of a cell and its faces (outward normals: x-, x+, y-, y+, z-, z+)
_CORNER = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
_FACE = np.array([(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)])


def layer_heights(first: float, ratio: float, count: int) -> np.ndarray:
    """Distances from the wall, starting with 0."""
    return np.concatenate([[0.0], np.cumsum(first * ratio ** np.arange(count))])


@dataclass
class HexMesh:
    points: np.ndarray
    faces: np.ndarray  # (n, 4) point indices; internal faces first, then patch by patch
    owner: np.ndarray
    neighbour: np.ndarray
    patches: list[dict[str, Any]]
    n_cells: int
    info: dict[str, Any] = field(default_factory=dict)

    def geometry(self) -> dict[str, np.ndarray]:
        """Face areas and centres, cell volumes and centres as OpenFOAM computes them."""
        p = self.points[self.faces]
        c0 = p.mean(axis=1)
        area, moment, size = np.zeros((len(p), 3)), np.zeros((len(p), 3)), np.zeros(len(p))
        for i in range(4):
            a, b = p[:, i], p[:, (i + 1) % 4]
            n = 0.5 * np.cross(b - a, c0 - a)
            m = np.linalg.norm(n, axis=1)
            area += n
            size += m
            moment += m[:, None] * (a + b + c0) / 3
        centre = moment / np.maximum(size, 1e-300)[:, None]
        n_int = len(self.neighbour)
        est, cnt = np.zeros((self.n_cells, 3)), np.zeros(self.n_cells)
        np.add.at(est, self.owner, centre)
        np.add.at(cnt, self.owner, 1)
        np.add.at(est, self.neighbour, centre[:n_int])
        np.add.at(cnt, self.neighbour, 1)
        est /= cnt[:, None]
        vol, cc = np.zeros(self.n_cells), np.zeros((self.n_cells, 3))
        pyramids = np.full(self.n_cells, np.inf)
        for cell, sign, f in ((self.owner, 1.0, slice(None)), (self.neighbour, -1.0, slice(0, n_int))):
            v = sign * np.einsum("ij,ij->i", area[f], centre[f] - est[cell]) / 3
            np.add.at(vol, cell, v)
            np.add.at(cc, cell, v[:, None] * (0.75 * centre[f] + 0.25 * est[cell]))
            np.minimum.at(pyramids, cell, v)
        return {"area": area, "face_centre": centre, "volume": vol, "cell_centre": cc / vol[:, None], "pyramid": pyramids}

    def quality(self) -> dict[str, float]:
        g = self.geometry()
        n = len(self.neighbour)
        d = g["cell_centre"][self.neighbour] - g["cell_centre"][self.owner[:n]]
        a = g["area"][:n]
        cos = np.einsum("ij,ij->i", d, a) / (np.linalg.norm(d, axis=1) * np.linalg.norm(a, axis=1))
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        cf = g["face_centre"][:n] - g["cell_centre"][self.owner[:n]]
        sv = cf - (np.einsum("ij,ij->i", a, cf) / np.einsum("ij,ij->i", a, d))[:, None] * d
        size = np.linalg.norm(sv, axis=1)
        unit = sv / np.maximum(size, 1e-300)[:, None]
        reach = np.abs(np.einsum("ij,ikj->ik", unit, self.points[self.faces[:n]] - g["face_centre"][:n, None])).max(axis=1)
        skew = size / np.maximum(0.2 * np.linalg.norm(d, axis=1), reach)
        return {"cells": self.n_cells, "volume": float(g["volume"].sum()), "min_volume": float(g["volume"].min()),
                "bad_pyramids": int((g["pyramid"] <= 0).sum()), "max_non_orthogonality": float(ang.max()),
                "mean_non_orthogonality": float(ang.mean()), "share_above_70": float((ang > 70).mean()),
                "max_skewness": float(skew.max()), "skew_faces": int((skew > 4).sum()),
                "wall_area": {p["name"]: float(np.linalg.norm(g["area"][p["start"]:p["start"] + p["n"]], axis=1).sum())
                              for p in self.patches if p["type"] == "wall"}}

    def write(self, folder: str | Path, region: str = "") -> None:
        """constant/polyMesh of an OpenFOAM case (constant/<region>/polyMesh with a region name)."""
        root = Path(folder) / "constant" / region / "polyMesh"
        root.mkdir(parents=True, exist_ok=True)
        location = "/".join(["constant", *([region] if region else []), "polyMesh"])

        def put(name: str, cls: str, body: str, note: str = "") -> None:
            head = f'FoamFile {{ version 2.0; format ascii; class {cls}; {note} location "{location}"; object {name}; }}\n'
            (root / name).write_text(head + body, encoding="utf-8", newline="\n")

        note = (f'note "nPoints:{len(self.points)} nCells:{self.n_cells} nFaces:{len(self.faces)} nInternalFaces:{len(self.neighbour)}";')
        put("points", "vectorField", f"{len(self.points)}\n(\n" + "\n".join("(%.12g %.12g %.12g)" % tuple(p) for p in self.points) + "\n)\n")
        put("faces", "faceList", f"{len(self.faces)}\n(\n" + "\n".join("4(%d %d %d %d)" % tuple(f) for f in self.faces) + "\n)\n")
        put("owner", "labelList", f"{len(self.owner)}\n(\n" + "\n".join(map(str, self.owner)) + "\n)\n", note)
        put("neighbour", "labelList", f"{len(self.neighbour)}\n(\n" + "\n".join(map(str, self.neighbour)) + "\n)\n", note)
        body = "".join(f"{p['name']} {{ type {p['type']}; nFaces {p['n']}; startFace {p['start']};" + (
            f" neighbourPatch {p['partner']}; matchTolerance 1e-4;"
            if p["type"] == "cyclic" else p.get("entry", " inGroups (wall);" if p["type"] == "wall" else "")) + " }\n" for p in self.patches)
        put("boundary", "polyBoundaryMesh", f"{len(self.patches)}\n(\n{body})\n")


def split_regions(mesh: HexMesh, scale: float = 1.0) -> dict[str, HexMesh]:
    """Fluid and solid of a mesh with ``liner`` as two meshes for conjugate heat transfer, open along z, lengths times ``scale``.

    Patches: ``inlet`` and ``outlet`` (z ends of the fluid), ``solid_end`` (z ends of the metal), ``cut`` (fluid faces at the z ends whose
    metal neighbour would lie outside), ``wet*`` (wetted surface, mappedWall pairs of the same name; across the periodic side in y
    they sample with an offset), and the y pairs, cold wall, gas side and cold end of the lattice as before."""
    nf, n = mesh.info["zones"]["fluid"], len(mesh.neighbour)
    length = mesh.info["length"]
    own, nb, faces = mesh.owner, mesh.neighbour, mesh.faces
    parts: dict[str, list[tuple[str, str, np.ndarray, np.ndarray, dict[str, Any]]]] = {"fluid": [], "solid": []}

    def add(region: str, name: str, kind: str, f: np.ndarray, o: np.ndarray, **more: Any) -> None:
        if len(f):
            parts[region].append((name, kind, f, o, more))

    def wet(name: str, f_fluid: np.ndarray, o_fluid: np.ndarray, f_solid: np.ndarray, o_solid: np.ndarray, offset: np.ndarray) -> None:
        for region, other, f, o, sign in (("fluid", "solid", f_fluid, o_fluid, 1), ("solid", "fluid", f_solid, o_solid, -1)):
            v = " ".join(f"{sign * scale * a + 0.0:.12g}" for a in offset)
            add(region, name, "mappedWall", f, o, entry=f" inGroups (wall wet); sampleMode nearestPatchFace; sampleRegion {other}; samplePatch {name}; offsetMode uniform; offset ({v});")

    touch = (own[:n] < nf) & (nb >= nf)
    wet("wet", faces[:n][touch], own[:n][touch], faces[:n][touch][:, [0, 3, 2, 1]], nb[touch], np.zeros(3))
    ends: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    by_name = {p["name"]: p for p in mesh.patches}
    for p in mesh.patches:
        i0 = np.arange(p["start"], p["start"] + p["n"])
        if p["type"] != "cyclic":
            for region, sel in (("fluid", own[i0] < nf), ("solid", own[i0] >= nf)):
                add(region, p["name"], "wall", faces[i0[sel]], own[i0[sel]])
            continue
        if not p["name"].endswith("_0"):
            continue
        q = by_name[p["partner"]]
        i1 = np.arange(q["start"], q["start"] + q["n"])
        d = np.array(p["shift"]) * [1.0, 1.0, length]  # from the faces i0 to their images i1
        s0, s1 = own[i0] >= nf, own[i1] >= nf
        if d[2] != 0:
            low, high = (i0, i1) if d[2] > 0 else (i1, i0)
            for here, there, end in ((low, high, "inlet"), (high, low, "outlet")):
                a, b = own[here] >= nf, own[there] >= nf
                for region, name, sel in (("fluid", end, ~a & ~b), ("fluid", "cut", ~a & b), ("solid", "solid_end", a)):
                    ends.setdefault((region, name), []).append((faces[here[sel]], own[here[sel]]))
            continue
        tag = p["name"][4:-2]
        for region, sel in (("fluid", ~s0 & ~s1), ("solid", s0 & s1)):
            if sel.any():
                add(region, p["name"], "cyclic", faces[i0[sel]], own[i0[sel]], partner=q["name"])
                add(region, q["name"], "cyclic", faces[i1[sel]], own[i1[sel]], partner=p["name"])
        m = ~s0 & s1
        wet(f"wet_{tag}_a", faces[i0[m]], own[i0[m]], faces[i1[m]], own[i1[m]], d)
        m = s0 & ~s1
        wet(f"wet_{tag}_b", faces[i1[m]], own[i1[m]], faces[i0[m]], own[i0[m]], -d)
    for (region, name), group in ends.items():
        add(region, name, "patch" if name in ("inlet", "outlet") else "wall", np.vstack([g[0] for g in group]), np.concatenate([g[1] for g in group]))

    out = {}
    for region, lo, hi in (("fluid", 0, nf), ("solid", nf, mesh.n_cells)):
        inside = (own[:n] >= lo) & (own[:n] < hi) & (nb >= lo) & (nb < hi)
        f, o, patches, start = [faces[:n][inside]], [own[:n][inside]], [], int(inside.sum())
        for name, kind, pf, po, more in parts[region]:
            f.append(pf)
            o.append(po)
            patches.append({"name": name, "type": kind, "n": len(po), "start": start, **more})
            start += len(po)
        used, new = np.unique(np.vstack(f), return_inverse=True)
        out[region] = HexMesh(mesh.points[used] * scale, new.reshape(-1, 4), np.concatenate(o) - lo, nb[inside] - lo, patches, hi - lo)
    return out


def _manifold_table() -> np.ndarray:
    """For the 256 fill patterns of the eight cells around a vertex: fluid and solid both face-connected (or absent)."""
    def connected(cells: set[tuple[int, ...]]) -> bool:
        if not cells:
            return True
        seen, todo = set(), [next(iter(cells))]
        while todo:
            c = todo.pop()
            if c in seen:
                continue
            seen.add(c)
            todo += [n for k in range(3) if (n := tuple(1 - v if i == k else v for i, v in enumerate(c))) in cells]
        return seen == cells

    pos = list(itertools.product((0, 1), repeat=3))
    out = np.zeros(256, bool)
    for code in range(256):
        full = {p for i, p in enumerate(pos) if code >> i & 1}
        out[code] = connected(full) and connected(set(pos) - full)
    return out


def _around(cells: np.ndarray, periodic: tuple[bool, bool, bool]) -> np.ndarray:
    """(..., 8) values of the eight cells around every vertex (last axis: product order); cells beyond a wall read as the wall cell."""
    a = cells
    for k in range(3):
        if periodic[k]:
            a = np.concatenate([np.take(a, [-1], axis=k), a], axis=k)
        else:
            a = np.concatenate([np.take(a, [0], axis=k), a, np.take(a, [-1], axis=k)], axis=k)
    out = []
    n = [a.shape[k] - 1 for k in range(3)]
    for o in itertools.product((0, 1), repeat=3):
        out.append(a[tuple(slice(o[k], o[k] + n[k]) for k in range(3))])
    return np.stack(out, axis=-1)


def _castellate(dist: np.ndarray, t: float, periodic: tuple[bool, bool, bool]) -> np.ndarray:
    """Fluid cells: dist > t, one connected region, manifold surface, no cell with walls on opposite sides."""
    from scipy import ndimage

    ok = _manifold_table()
    fluid = dist > t
    bits = 1 << np.arange(8)
    index = np.arange(dist.size).reshape(dist.shape)
    near = _around(index, periodic).reshape(-1, 8)

    def largest(f: np.ndarray) -> np.ndarray:
        lab, n = ndimage.label(f)
        parent = np.arange(n + 1)

        def find(i: int) -> int:
            while parent[i] != i:
                i = parent[i]
            return i

        for k in range(3):
            if periodic[k]:
                a, b = np.take(lab, 0, axis=k).ravel(), np.take(lab, -1, axis=k).ravel()
                for i, j in {(i, j) for i, j in zip(a.tolist(), b.tolist(), strict=True) if i and j}:
                    parent[find(i)] = find(j)
        root = np.array([find(i) for i in range(n + 1)])
        size = np.bincount(root[lab].ravel(), minlength=n + 1)
        size[0] = 0
        return root[lab] == size.argmax()

    for it in range(200):
        # cells squeezed between two walls
        thin = np.zeros_like(fluid)
        for k in range(3):
            side = [np.roll(fluid, s, axis=k) for s in (1, -1)]
            if not periodic[k]:
                np.moveaxis(side[0], k, 0)[0] = True
                np.moveaxis(side[1], k, 0)[-1] = True
            thin |= fluid & ~side[0] & ~side[1]
        fluid &= ~thin
        f = fluid.ravel()
        bad = ~ok[(f[near] * bits).sum(axis=1)]
        if not bad.any() and not thin.any():
            new = largest(fluid)
            if (new == fluid).all():
                return fluid
            fluid = new
            continue
        cells, d = near[bad], dist.ravel()
        # open the solid cell farthest from the wall; in later rounds close the fluid cell nearest to the wall
        if it % 4 < 3 and it < 100:
            pick = np.where(f[cells], -np.inf, d[cells]).argmax(axis=1)
            f[cells[np.arange(len(cells)), pick]] = True
        else:
            pick = np.where(f[cells], d[cells], np.inf).argmin(axis=1)
            f[cells[np.arange(len(cells)), pick]] = False
        fluid = f.reshape(dist.shape)
    raise RuntimeError("the castellated surface could not be made manifold; use a finer grid")


def _pyramids(q: np.ndarray) -> np.ndarray:
    """(n, 6) volumes of the face pyramids of hexahedra with corners (n, 8, 3), computed as OpenFOAM does."""
    area, mid = [], []
    for f in _FACE:
        r = q[:, f]
        c0 = r.mean(axis=1)
        n = [0.5 * np.cross(r[:, (i + 1) % 4] - r[:, i], c0 - r[:, i]) for i in range(4)]
        w = [np.linalg.norm(k, axis=1) for k in n]
        area.append(sum(n))
        mid.append(sum(w[i][:, None] * (r[:, i] + r[:, (i + 1) % 4] + c0) / 3 for i in range(4)) / np.maximum(sum(w), 1e-300)[:, None])
    centre = np.mean(mid, axis=0)
    return np.stack([np.einsum("ij,ij->i", a, c - centre) / 3 for a, c in zip(area, mid, strict=True)], axis=1)


def _wall_samples(phi: Callable[[np.ndarray], np.ndarray], size: tuple[float, float, float], n: int = 112, margin: float = 0.2) -> np.ndarray:
    """Points on phi = 0 in the box widened by ``margin``, along z in slabs."""
    from skimage.measure import marching_cubes

    out = []
    for z0 in np.arange(-margin, size[2] + margin - 1e-9, 1.0):
        ax = [np.arange(-margin, size[0] + margin, 1 / n), np.arange(-margin, size[1] + margin, 1 / n),
              np.arange(z0, min(z0 + 1.0, size[2] + margin) + 1.5 / n, 1 / n)]
        x = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
        v = marching_cubes(phi(x.reshape(-1, 3)).reshape(x.shape[:3]), 0.0, spacing=(1 / n,) * 3)[0]
        out.append(v + [a[0] for a in ax])
    return np.vstack(out)


def _corner_samples(phi: Callable[[np.ndarray], np.ndarray], x: float, length: float = 1.0, n: int = 400, margin: float = 0.2) -> np.ndarray:
    """Points on phi = 0 in the plane of a flat wall."""
    from skimage.measure import find_contours

    a, b = np.arange(-margin, 1 + margin, 1 / n), np.arange(-margin, length + margin, 1 / n)
    g = np.stack(np.meshgrid([x], a, b, indexing="ij"), -1)
    lines = find_contours(phi(g.reshape(-1, 3)).reshape(len(a), len(b)), 0.0)
    q = np.vstack(lines) / n - margin
    return np.column_stack([np.full(len(q), x), q])


def build_mesh(phi: Callable[[np.ndarray], np.ndarray], *, n: int, layers: np.ndarray, height: float = 0.0, smoothing: int = 60,
               length: int = 1, liner: np.ndarray | None = None, verbose: bool = False) -> HexMesh:
    """Mesh of phi > 0 in the unit cell (``height`` = 0) or in the strip 0 < x < height. ``n``: grid cells per unit length,
    ``layers``: wall distances of the layer points (``layer_heights``), ``phi``: level set of an (m, 3) array, period 1.
    ``length``: cells along z. ``liner``: distances of the plate's points below x = 0 (first entry 0), strips only."""
    strip = height > 0
    t = float(layers[-1])
    periodic = (not strip, True, True)
    count = np.array([max(3, round(n * (height - 2 * t))) if strip else n, n, n * length])
    if liner is not None and not strip:
        raise ValueError("a liner needs a strip (height > 0)")
    nv = count + ~np.array(periodic)
    step = np.array([(height - 2 * t) / count[0] if strip else 1 / n, 1 / n, 1 / n])
    base = np.array([t if strip else 0.0, 0.0, 0.0])

    def grad(p: np.ndarray, e: float = 1e-4) -> np.ndarray:
        return np.stack([(phi(p + d) - phi(p - d)) / (2 * e) for d in e * np.eye(3)], axis=-1)

    idx = np.stack(np.meshgrid(*(np.arange(c) for c in count), indexing="ij"), -1).reshape(-1, 3)
    centre = base + (idx + 0.5) * step
    gn = np.linalg.norm(grad(centre), axis=1)
    tree = cKDTree(_wall_samples(phi, (height if strip else 1.0, 1.0, float(length))))
    dist = (np.sign(phi(centre)) * tree.query(centre)[0]).reshape(count)
    fluid = _castellate(dist, t, periodic)

    # core cells and their vertices on the torus; shift = periodic image
    cells = np.argwhere(fluid)
    raw = cells[:, None, :] + _CORNER[None]
    wrap = np.where(periodic, count, 10**9)
    shift = raw // wrap
    vert = raw % wrap
    vid = np.ravel_multi_index(np.moveaxis(vert, -1, 0), nv)
    used, vid = np.unique(vid, return_inverse=True)
    vid = vid.reshape(-1, 8)
    grid = base + np.stack(np.unravel_index(used, nv), -1) * step
    m = len(used)
    period = np.array([1.0, 1.0, float(length)])

    # surface quads: cell faces without a fluid neighbour
    quads, qshift, kind = [], [], []
    for f in range(6):
        k, s = f // 2, 1 if f % 2 else -1
        nb = cells.copy()
        nb[:, k] += s
        wall = np.zeros(len(cells), bool)
        if not periodic[k]:
            wall = (nb[:, k] < 0) | (nb[:, k] >= count[k])
        inside = ~wall
        nb %= count
        free = wall | (inside & ~fluid[tuple(nb.T)])
        quads.append(vid[free][:, _FACE[f]])
        qshift.append(shift[free][:, _FACE[f]])
        kind.append(np.where(wall[free], 1 if s < 0 else 2, 0))
    Q, QS, kind_q = np.vstack(quads), np.vstack(qshift), np.concatenate(kind)

    on = [np.zeros(m, bool) for _ in range(3)]  # vertex touches lattice, hot, cold
    for i in range(3):
        on[i][Q[kind_q == i].ravel()] = True
    surface = on[0] | on[1] | on[2]
    flat = on[1] | on[2]

    # edges; relative grid position of the neighbour from the shifts
    def edges_of(v: np.ndarray, s: np.ndarray, pairs: Any) -> tuple[np.ndarray, np.ndarray]:
        e = np.vstack([v[:, [a, b]] for a, b in pairs])
        d = np.vstack([(grid[v[:, b]] + s[:, b] * period) - (grid[v[:, a]] + s[:, a] * period) for a, b in pairs])
        e, d = np.vstack([e, e[:, ::-1]]), np.vstack([d, -d])
        _, q = np.unique(e[:, 0] * m + e[:, 1], return_index=True)
        return e[q], d[q]

    def averaging(e: np.ndarray, d: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
        deg = np.maximum(np.bincount(e[:, 0], minlength=m), 1)
        w = sp.csr_matrix((1 / deg[e[:, 0]], (e[:, 0], e[:, 1])), shape=(m, m))
        off = np.stack([np.bincount(e[:, 0], d[:, k], m) for k in range(3)], -1) / deg[:, None]
        return w, off

    cube = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    ring = [(0, 1), (1, 2), (2, 3), (3, 0)]
    W, off = averaging(*edges_of(vid, shift, cube))
    Ws, offs = averaging(*edges_of(Q, QS, ring))
    # corner vertices only slide along the corner line
    corner = on[0] & flat
    Wc = offc = None
    if corner.any():
        e, d = edges_of(Q, QS, ring)
        keep = corner[e[:, 0]] & corner[e[:, 1]]
        Wc, offc = averaging(e[keep], d[keep])
        has = np.bincount(e[keep][:, 0], minlength=m) > 1

    x_wall = np.where(on[2], height, 0.0)
    corner_tree = [cKDTree(_corner_samples(phi, x, float(length))) if (corner & f).any() else None for x, f in ((0.0, on[1]), (height, on[2]))]

    def project(p: np.ndarray, sel: np.ndarray, rounds: int) -> None:
        """Newton steps to phi = 0 (corner vertices: inside the plane of the flat wall). Where phi is nearly stationary the steps
        can run away; such points take the nearest wall sample as their start instead."""
        c = corner[sel]

        def newton(q: np.ndarray, k: int) -> np.ndarray:
            for _ in range(k):
                gq = grad(q)
                gq[c, 0] = 0.0
                dq = -(phi(q) / np.maximum((gq**2).sum(axis=1), 0.02 * gn.mean() ** 2))[:, None] * gq
                size = np.linalg.norm(dq, axis=1, keepdims=True)
                q = q + dq * np.minimum(1, 0.5 * step[1] / np.maximum(size, 1e-12))
            return q

        start = p[sel]
        near, sample = np.empty(len(sel)), np.empty((len(sel), 3))
        near[~c], k = tree.query(start[~c])
        sample[~c] = tree.data[k]
        for side, tr in zip(on[1:], corner_tree, strict=True):
            if tr is not None:
                f = c & side[sel]
                near[f], k = tr.query(start[f])
                sample[f] = tr.data[k]
        q = newton(start.copy(), rounds)
        lost = (np.linalg.norm(q - start, axis=1) > 1.3 * near + 0.01) | (np.abs(phi(q)) > 0.05)
        if lost.any():
            restart = np.where(lost[:, None], sample, q)
            q = np.where(lost[:, None], newton(restart, 3), q)
        p[sel] = q

    wall_point = grid.copy()  # points on the walls, for surface vertices
    lat = np.flatnonzero(on[0])
    only_flat = np.flatnonzero(flat & ~on[0])
    wall_point[flat, 0] = x_wall[flat]
    project(wall_point, lat, 12)
    scale = np.ones(m)  # local share of the layer thickness, reduced where cells fold
    flat_n = np.zeros((m, 3))
    flat_n[flat, 0] = np.where(on[2][flat], -1.0, 1.0)

    def inner_points(sel_scale: np.ndarray) -> np.ndarray:
        normal = np.zeros((m, 3))
        ng = grad(wall_point[lat])
        normal[lat] = ng / np.maximum(np.linalg.norm(ng, axis=1, keepdims=True), 1e-12)
        direction = normal + flat_n
        dot = np.einsum("ij,ij->i", normal, flat_n)
        direction[corner] /= np.maximum(1 + dot[corner], 0.35)[:, None]  # same distance to both walls
        return wall_point + (t * sel_scale)[:, None] * direction

    def relax(rounds: int) -> None:
        """Spread the wall points evenly over the walls."""
        for it in range(rounds):
            u = wall_point - grid
            new = grid + Ws @ u + offs
            if corner.any():
                along = grid + Wc @ u + offc
                new[corner] = np.where(has[corner, None], along[corner], wall_point[corner])
            wall_point[surface] = 0.5 * wall_point[surface] + 0.5 * new[surface]
            wall_point[flat, 0] = x_wall[flat]
            project(wall_point, lat, 12 if it == rounds - 1 else 2)

    def corner_scale() -> np.ndarray:
        """Layer thickness at a corner such that its inner point stays within half a cell along both walls."""
        out = np.ones(m)
        if corner.any():
            ng = grad(wall_point[corner])
            cos = np.einsum("ij,ij->i", ng, flat_n[corner]) / np.linalg.norm(ng, axis=1)
            foot = np.sqrt((1 - cos) / np.maximum(1 + cos, 1e-3))  # distance along the walls per layer thickness
            out[corner] = np.minimum(1.0, 0.45 * step[1] / t / np.maximum(foot, 1e-6))
        return out

    def spread(sc: np.ndarray, slope: float = 1.35, rounds: int = 8) -> np.ndarray:
        """Limit the growth of the layer thickness from one wall point to the next."""
        for _ in range(rounds):
            nb = np.full(m, np.inf)
            np.minimum.at(nb, ring_edges[:, 0], sc[ring_edges[:, 1]])
            sc = np.where(surface, np.minimum(sc, slope * nb), 1.0)
        return sc

    free = np.flatnonzero(~surface)
    fixed = np.flatnonzero(surface)
    A = (sp.identity(m, format="csr") - W)[free]
    a_ff, a_fs = A[:, free], A[:, fixed]

    def interior(inner: np.ndarray) -> np.ndarray:
        """Laplace smoothing of the core vertices with fixed inner points (every free vertex has six neighbours: symmetric)."""
        pos = grid.copy()
        pos[surface] = inner[surface]
        if len(free):
            u = pos - grid
            rhs = off[free] - a_fs @ u[fixed]
            for k in range(3):
                u[free, k] = cg(a_ff, rhs[:, k], rtol=1e-6, maxiter=2000)[0]
            pos = grid + u
        return pos

    relax(smoothing)
    ring_edges = edges_of(Q, QS, ring)[0]
    scale = spread(np.maximum(corner_scale(), 0.1))
    inner = inner_points(scale)
    pos = interior(inner)
    # repair: move the vertices of bad cells where this improves the worst cell around them; wall points slide on their wall
    def on_wall(q: np.ndarray, v: int) -> np.ndarray:
        q = q.copy()
        if flat[v]:
            q[:, 0] = x_wall[v]
        if on[0][v]:
            for _ in range(4):
                gq = grad(q)
                if flat[v]:
                    gq[:, 0] = 0.0
                q -= (phi(q) / np.maximum((gq**2).sum(axis=1), 0.02 * gn.mean() ** 2))[:, None] * gq
            q[np.abs(phi(q)) > 1e-3] = np.nan
        return q

    both = np.vstack([pos, wall_point])
    hexes = np.vstack([vid, np.concatenate([Q, Q + m], axis=1)])  # core cells, then whole layer columns, then solid cells
    hex_shift = np.vstack([shift, np.concatenate([QS, QS], axis=1)])
    solid_v = solid_s = np.zeros((0, 8), int)
    on_plane = np.zeros(0)  # x of the flat wall for solid vertices on it, else nan
    if liner is not None:
        # The metal gets one layer of cells along the lattice surface: without it, cells at the stair steps would have two faces on the
        # same smooth surface. Solid vertices are the grid points in the metal, then one inner point per vertex of the lattice surface.
        # ``lookup``: grid vertex number -> vertex number in ``both``
        sc_ = np.argwhere(~fluid)
        raw = sc_[:, None, :] + _CORNER[None]
        solid_s, vert = raw // wrap, raw % wrap
        sv_ = np.ravel_multi_index(np.moveaxis(vert, -1, 0), nv)
        lookup = np.full(int(np.prod(nv)), -1)
        lookup[used[lat]] = 0
        new = np.unique(sv_[lookup[sv_] < 0])
        lookup[new] = 2 * m + np.arange(len(new))
        lookup[used[lat]] = 2 * m + len(new) + np.arange(len(lat))
        solid_v = lookup[sv_]
        ijk = np.stack(np.unravel_index(np.concatenate([new, used[lat]]), nv), -1)
        on_plane = np.where(ijk[:, 0] == 0, 0.0, np.where(ijk[:, 0] == nv[0] - 1, height, np.nan))
        start_pos = base + ijk * step
        into = -grad(wall_point[lat])
        into[~np.isnan(on_plane[len(new):]), 0] = 0.0
        start_pos[len(new):] = wall_point[lat] + 0.5 * step.min() * into / np.maximum(np.linalg.norm(into, axis=1, keepdims=True), 1e-12)
        start_pos[:, 0] = np.where(np.isnan(on_plane), start_pos[:, 0], on_plane)
        both = np.vstack([both, start_pos])
        # Laplace smoothing, vertices on a flat wall stay in its plane
        e = np.vstack([solid_v[:, [a, b]] for a, b in cube])
        d = np.vstack([(solid_s[:, b] - solid_s[:, a]) * period for a, b in cube]).astype(float)
        _, q = np.unique(np.sort(e, axis=1) @ [len(both), 1], return_index=True)
        e, d = e[q], d[q]
        N_ = len(both)
        G = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N_, N_))
        G = G + G.T
        lap = sp.diags(np.asarray(G.sum(axis=1)).ravel()) - G
        for k in range(3):
            rhs = np.bincount(e[:, 0], d[:, k], N_) - np.bincount(e[:, 1], d[:, k], N_)
            go = np.arange(2 * m, 2 * m + len(new))
            if k == 0:
                go = go[np.isnan(on_plane[:len(new)])]
            stay = np.ones(N_, bool)
            stay[go] = False
            both[go, k] = cg(lap[go][:, go], rhs[go] - lap[go][:, stay] @ both[stay, k], x0=both[go, k], rtol=1e-6, maxiter=3000)[0]
        # quads of the plane x = 0, one below every grid cell: hot wall of the fluid and foot of the lattice
        plane = np.full((count[1], count[2], 4), -1)
        ps = np.zeros((count[1], count[2], 4, 3), int)
        low = _FACE[0][[0, 3, 2, 1]]  # (0, 3, 7, 4): seen from the plate, normal towards +x
        for c_, v_, s_ in ((cells, vid + m, shift), (sc_, solid_v, solid_s)):
            at0 = c_[:, 0] == 0
            plane[c_[at0, 1], c_[at0, 2]] = v_[at0][:, low]
            ps[c_[at0, 1], c_[at0, 2]] = s_[at0][:, low]
        plane, ps = plane.reshape(-1, 4), ps.reshape(-1, 4, 3)
        # the layer in the metal and its foot on the plate
        inner_of = np.full(m, -1)
        inner_of[lat] = 2 * m + len(new) + np.arange(len(lat))
        quad, quad_s = Q[kind_q == 0], QS[kind_q == 0]
        solid_v = np.vstack([solid_v, np.concatenate([quad + m, inner_of[quad]], axis=1)])
        solid_s = np.vstack([solid_s, np.concatenate([quad_s, quad_s], axis=1)])
        ground_level = used < nv[1] * nv[2]
        for i in range(4):
            k = (i + 1) % 4
            foot = ground_level[quad[:, i]] & ground_level[quad[:, k]]
            va, vb, sa, sb = quad[foot, i], quad[foot, k], quad_s[foot, i], quad_s[foot, k]
            plane = np.vstack([plane, np.stack([va + m, inner_of[va], inner_of[vb], vb + m], axis=1)])
            ps = np.vstack([ps, np.stack([sa, sa, sb, sb], axis=1)])
        # in the repair they count as the top of a cell of the plate
        hexes = np.vstack([hexes, solid_v, np.concatenate([plane, plane], axis=1)])
        hex_shift = np.vstack([hex_shift * period, solid_s * period, np.concatenate([ps * period - [step[1], 0, 0], ps * period], axis=1)])
    else:
        hex_shift = hex_shift * period
    unit = np.prod(step) / 6
    share = layers / t

    def rate(q: np.ndarray, column: np.ndarray, levels: Any = (0, -1)) -> np.ndarray:
        """Quality of cells, 1 = good enough, <= 0 = invalid; for a layer column that of its worst layer cell among ``levels``."""
        out = np.empty(len(q))
        out[~column] = _pyramids(q[~column]).min(axis=1) / (0.02 * unit)
        c = q[column]
        worst = np.full(len(c), np.inf)
        for j in np.unique(np.arange(len(share) - 1)[list(levels)]):
            near, far_ = c[:, 4:] + share[j] * (c[:, :4] - c[:, 4:]), c[:, 4:] + share[j + 1] * (c[:, :4] - c[:, 4:])
            pyr = _pyramids(np.concatenate([far_, near], axis=1))
            worst = np.minimum(worst, pyr.min(axis=1) / (0.1 * np.maximum(np.abs(pyr).mean(axis=1), 1e-30)))
        out[column] = worst
        return out

    is_col = (np.arange(len(hexes)) >= len(vid)) & (np.arange(len(hexes)) < len(vid) + len(Q))
    every = range(len(share) - 1)
    score = rate(both[hexes] + hex_shift, is_col, every)
    bad0 = int((score < 1).sum())
    use = sp.csr_matrix((np.ones(hexes.size), (hexes.ravel(), np.repeat(np.arange(len(hexes)), 8))), shape=(len(both), len(hexes)))
    direction = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], float)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    sweeps = 0
    stuck = np.zeros(len(both), bool)  # tried without success since the cells around last changed
    history: list[int] = []
    for sweeps in range(1, 61):
        todo = np.unique(hexes[score < 1])
        todo = todo[(todo < m) | (todo >= 2 * m) | (sweeps > 2)]  # wall points only if the inner points are not enough
        todo = todo[~stuck[todo]]
        size = np.array([(0.12, 0.3, 0.05, 0.015)[sweeps % 4]])
        if verbose:
            print("repair", sweeps, "bad cells", int((score < 1).sum()), "vertices", len(todo))
        history.append(int((score < 1).sum()))
        if not history[-1] or (not len(todo) and sweeps > 4):
            break
        if sweeps > 16 and min(history[-12:]) > 0.9 * min(history[:-12]):
            break  # goes back and forth: another grid is quicker
        for v in todo:
            inc = use.indices[use.indptr[v]:use.indptr[v + 1]]
            here = hexes[inc] == v
            now = min(score[inc].min(), 1.0)
            if now >= 1:
                continue
            q0 = both[hexes[inc]] + hex_shift[inc]
            move = (size[:, None, None] * step[1] * direction).reshape(-1, 3)
            if m <= v < 2 * m:
                move = on_wall(both[v] + move, v - m) - both[v]
            elif v >= 2 * m and not np.isnan(on_plane[v - 2 * m]):
                move = move * [0.0, 1.0, 1.0]
            q = q0[None] + here[None, :, :, None] * move[:, None, None, :]
            val = rate(q.reshape(-1, 8, 3), np.tile(is_col[inc], len(move))).reshape(len(move), -1).min(axis=1)
            val[np.isnan(val)] = -np.inf
            best = int(val.argmax())
            if val[best] > now + 1e-6:
                both[v] += move[best]
                score[inc] = rate(q[best], is_col[inc])
                stuck[hexes[inc]] = False
            elif sweeps % 4 == 0:
                stuck[v] = True
    score = rate(both[hexes] + hex_shift, is_col, every)
    pos = both[:m]
    inner, wall_point, solid_pos = pos, both[m:2 * m], both[2 * m:]
    if verbose:
        print("cells below target before and after the repair:", bad0, int((score < 1).sum()), "invalid:", int((score <= 0).sum()))

    # assemble all cells: core, then layers from the wall point outwards
    nl = len(layers) - 1
    sid = np.full(m, -1)
    sv = np.flatnonzero(surface)
    sid[sv] = np.arange(len(sv))
    # torus points: m core vertices (= last layer level), then levels 0 .. nl-1 of the surface vertices
    frac = layers[:-1] / t
    pts = np.vstack([pos, *(wall_point[sv] + f * (inner[sv] - wall_point[sv]) for f in frac)])

    def level(v: np.ndarray, j: int) -> np.ndarray:
        return v if j == nl else m + j * len(sv) + sid[v]

    C = [vid]
    S = [shift]
    for j in range(nl, 0, -1):
        # the quad is outward of the core cell: its reverse is the bottom of the layer cell seen from the core
        C.append(np.concatenate([level(Q, j), level(Q, j - 1)], axis=1))
        S.append(np.concatenate([QS, QS], axis=1))
    n_core = len(vid)
    n_fluid = n_core + nl * len(Q)
    n_lattice = 0
    if liner is not None:
        # solid numbering: wall points are level 0 of the surface vertices, solid vertices follow all fluid points
        off_s = len(pts)
        pts = np.vstack([pts, solid_pos])
        to_pts = np.concatenate([np.full(m, -1), np.where(sid >= 0, m + sid, -1), off_s + np.arange(len(solid_pos))])
        C.append(to_pts[solid_v])
        S.append(solid_s)
        n_lattice = len(solid_v)
        plane = to_pts[plane]
        ground, inv_g = np.unique(plane, return_inverse=True)
        inv_g = inv_g.reshape(-1, 4)
        prev = plane
        for d_ in liner[1:]:
            low_ids = len(pts) + inv_g
            q_ = pts[ground].copy()
            q_[:, 0] = -d_
            pts = np.vstack([pts, q_])
            C.append(np.concatenate([low_ids, prev], axis=1))
            S.append(np.concatenate([ps, ps], axis=1))
            prev = low_ids
    C_all, S_all = np.vstack(C), np.vstack(S)
    nc = len(C_all)
    # faces: core cells use _FACE; layer cells (bottom 0-3 = core side with outward normal towards the wall, top 4-7 wall side)
    layer_face = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    fv, fs, fc = [], [], []
    plate_face = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    for block, table, start in ((slice(0, n_core), _FACE, 0), (slice(n_core, n_fluid), layer_face, n_core),
                                (slice(n_fluid, n_fluid + n_lattice), _FACE, n_fluid), (slice(n_fluid + n_lattice, nc), plate_face, n_fluid + n_lattice)):
        for tri in table:
            fv.append(C_all[block][:, tri])
            fs.append(S_all[block][:, tri])
            fc.append(np.arange(start, start + len(fv[-1])))
    FV, FS, FC = np.vstack(fv), np.vstack(fs), np.concatenate(fc)
    key = np.sort(FV, axis=1)
    order = np.lexsort(key.T[::-1])
    key = key[order]
    same = (key[1:] == key[:-1]).all(axis=1)
    first = np.flatnonzero(np.concatenate([same, [False]]))
    single = np.ones(len(key), bool)
    single[first] = single[first + 1] = False
    a, b = order[first], order[first + 1]
    swap = FC[a] > FC[b]
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    # translation between the two images of the face
    pa = np.argsort(FV[a], axis=1)[:, 0]
    pb = np.argsort(FV[b], axis=1)[:, 0]
    r = np.arange(len(a))
    delta = FS[a, pa] - FS[b, pb]
    inside = (delta == 0).all(axis=1)

    point_id: dict[int, int] = {}
    npt = len(pts)

    def globalize(v: np.ndarray, s: np.ndarray) -> np.ndarray:
        code = v + npt * (s[..., 0] + 2 * s[..., 1] + 4 * s[..., 2])
        return code

    faces, owner, neigh = [], [], []
    ia, ib = a[inside], b[inside]
    o = np.lexsort([FC[ib], FC[ia]])
    faces.append(globalize(FV[ia[o]], FS[ia[o]]))
    owner.append(FC[ia[o]])
    neigh.append(FC[ib[o]])
    patches: list[dict[str, Any]] = []
    start = len(ia)

    def add(name: str, kind_: str, v: np.ndarray, own: np.ndarray, **more: Any) -> None:
        nonlocal start
        faces.append(v)
        owner.append(own)
        patches.append({"name": name, "type": kind_, "n": len(own), "start": start, **more})
        start += len(own)

    # walls: single faces are the outer quads of the last layer
    q = order[single]
    layer = FC[q] < n_fluid
    qk = np.where(layer, kind_q[(FC[q] - n_core) % len(Q)], np.where(FC[q] < n_fluid + n_lattice, 4, 3))
    for i, name in enumerate(("lattice", "hot", "cold", "gas_side", "lattice_end")):
        s = q[qk == i]
        if len(s):
            s = s[np.argsort(FC[s])]
            add(name, "wall", globalize(FV[s], FS[s]), FC[s])
    # periodic pairs, one per translation; delta > 0: face of cell a lies on the far side
    ca, cb, dl = a[~inside], b[~inside], delta[~inside]
    lead = np.array([d[np.flatnonzero(d)[0]] for d in dl]) if len(dl) else np.zeros(0)
    far, near_ = np.where(lead > 0, ca, cb), np.where(lead > 0, cb, ca)
    dl = dl * np.sign(lead)[:, None].astype(int) if len(dl) else dl
    names = "xyz"
    for d in np.unique(dl, axis=0) if len(dl) else []:
        sel = (dl == d).all(axis=1)
        f1, f0 = far[sel], near_[sel]
        o = np.argsort(FC[f0])
        f1, f0 = f1[o], f0[o]
        # near face: own order; far face: same first vertex, reversed
        v0, v1 = FV[f0], FV[f1]
        pos1 = (v1 == v0[:, :1]).argmax(axis=1)
        take = (pos1[:, None] + np.arange(4)) % 4
        rows = np.arange(len(v1))[:, None]
        tag = "".join(names[k] + ("n" if d[k] < 0 else "") for k in range(3) if d[k])
        vec = [float(v) for v in d]
        add(f"per_{tag}_0", "cyclic", globalize(v0, FS[f0]), FC[f0], partner=f"per_{tag}_1", shift=vec)
        add(f"per_{tag}_1", "cyclic", globalize(v1[rows, take], FS[f1][rows, take]), FC[f1], partner=f"per_{tag}_0", shift=[-v for v in vec])
    del point_id, r
    code = np.vstack(faces)
    uniq, inv = np.unique(code, return_inverse=True)
    img = uniq // npt
    xyz = pts[uniq % npt] + np.stack([img & 1, img >> 1 & 1, img >> 2 & 1], -1) * period
    info = {"n": n, "length": length, "layers": nl, "layer_thickness": t, "first_layer": float(layers[1]), "core_cells": n_core, "surface_quads": len(Q), "thin_layer_share": float((scale[surface] < 0.99).mean()), "min_layer_scale": float(scale.min()),
            "repaired_cells": bad0, "repair_sweeps": sweeps, "cells_below_target": int((score < 1).sum())}
    if liner is not None:
        info["zones"] = {"fluid": n_fluid, "solid": nc - n_fluid}
    return HexMesh(xyz, inv.reshape(-1, 4), np.concatenate(owner), np.concatenate(neigh), patches, nc, info)
