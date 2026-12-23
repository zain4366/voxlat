"""Rocket cooling jacket geometry (Task R9): numpy implicit, the specification mirrored by ``RocketField.cs``.

Units mm, x = engine axis (0 at the throat, injector at negative x), theta from +y. Printed injector face down, so the
build direction is +x. Signed distance: negative = solid; only the sign defines the part.

Meridional coordinates: every point (x, r) is projected on the hot-gas wall (extended tangentially beyond both ends), which
gives the arc length s and the distance d from the hot wall. (s, d) is tabulated on an (x, r) grid; all design fields are
tables in s. Nothing else depends on x and r, so the table file is the complete input of the C# exporter.

  liner        0 <= d <= t_l
  lattice gap  t_l <= d <= t_l + h(s), closed at both ends by walls of thickness ``end_wall``
  outer wall   next t_o
  lattice      phi(u_n, u_t, u_s) <= c(w(s), rho(s)),  u_n = (d - t_l) / L,  u_s = integral of ds_mid / L (arc length of the
               mid-gap surface), u_t = N theta / 2 pi

The circumference changes by a factor of about three, so the number of cells around N cannot be constant. The wall is divided
into sections with constant N (a multiple of ``multiple``, so that every sector of 360/multiple degrees is periodic). At a
section border the two level sets are blended over about one cell and divided by sqrt((1-b)^2 + b^2), which keeps the amplitude
of two uncorrelated fields and therefore the density.

Manifolds: a ring at each end with a teardrop section (45 deg roof, prints without support; the outside also has a 45 deg
underside, which fills the wedge between the outlet ring and the flange), connected to the gap by a row of
windows through the outer wall. The wall between the windows ties the lattice, so the thin liner keeps its support against the
coolant pressure. Radial ports, and a flange with bolt holes upstream of the injector plane.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from voxlat.export.maskio import VoxelMask
from voxlat.geometry.tpms import level_set, threshold_from_table

__all__ = ["RocketExportOptions", "RocketField", "build_picogk", "check_enclosed_voids", "check_topology", "check_window", "probe_csharp", "ring_radius", "sector_mask"]

SCHEMA = "voxlat-rocket-export/1"


@dataclass(frozen=True)
class RocketExportOptions:
    """Lengths in mm."""

    liner: float = 0.8
    outer_wall: float = 1.5
    end_wall: float = 2.5
    multiple: int = 12  # cells around are a multiple of this number
    transition: float = 1.0  # width of a section border, in cells
    inlet_radius: float = 5.0  # inner radius of the ring sections (inlet at the nozzle exit)
    outlet_radius: float = 8.0
    ring_wall: float = 2.0
    ring_offset: float = 0.55  # ring centre above the outer wall, in ring radii
    window_width: float = 4.0  # tangential width of a window
    window_fraction: float = 0.6  # open share of the circumference
    ports: int = 2
    flange_thickness: float = 8.0
    flange_width: float = 14.0  # beyond the outlet ring
    bolts: int = 12
    bolt_diameter: float = 6.6
    map_step: float = 0.2
    overlap: float = 0.1  # lattice into the walls


def ring_radius(mass_flow: float, density: float, dynamic_pressure: float, ports: int = 2) -> float:
    """Ring section radius (mm) for a flow split to both sides of every port at the given dynamic pressure (Pa)."""
    speed = math.sqrt(2 * dynamic_pressure / density)
    return 1e3 * math.sqrt(mass_flow / (2 * ports) / (density * speed) / math.pi)


def _teardrop(a: Any, b: Any, radius: float) -> np.ndarray:
    """Circle with a 45 degree roof towards +a."""
    b = np.abs(b)
    return np.where(a > b, (a + b) / math.sqrt(2), np.hypot(a, b)) - radius


class RocketField:
    def __init__(self, x: Any, r: Any, fields: dict[str, Any], options: RocketExportOptions | None = None, label: str = "") -> None:
        """Hot wall points (x, r) and the design fields ``rho``, ``w``, ``cell_size``, ``gap`` at them, all lengths in mm."""
        o = self.options = options or RocketExportOptions()
        self.label = label
        i = np.argsort(x)
        x, r = np.asarray(x, float)[i], np.asarray(r, float)[i]
        f = {k: np.asarray(v, float)[i] for k, v in fields.items()}
        self.x0, self.x1 = float(x[0]), float(x[-1])
        # fine wall curve, extended along the end tangents
        xf = np.linspace(x[0], x[-1], 8001)
        rf = PchipInterpolator(x, r)(xf)
        ext = 40.0
        t0 = (rf[1] - rf[0]) / (xf[1] - xf[0])
        t1 = (rf[-1] - rf[-2]) / (xf[-1] - xf[-2])
        n = 401
        a, b = np.linspace(-ext, 0, n)[:-1], np.linspace(0, ext, n)[1:]
        X = np.concatenate([x[0] + a, xf, x[-1] + b])
        R = np.concatenate([rf[0] + t0 * a, rf, rf[-1] + t1 * b])
        S = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(R)))])
        S -= S[n - 1]
        self.length = float(S[n - 1 + len(xf) - 1])
        self.wall = (X, R, S)

        # tables in s (uniform); constant beyond the ends
        self.s = np.linspace(-ext, self.length + ext, int((self.length + 2 * ext) / 0.05) + 1)
        xs = np.clip(np.interp(self.s, S, X), self.x0, self.x1)
        tab = {k: PchipInterpolator(x, v)(xs) for k, v in f.items()}
        self.rho, self.w, self.L, self.h = tab["rho"], np.clip(tab["w"], 0, 1), tab["cell_size"], tab["gap"]
        self.c = np.asarray(threshold_from_table(self.w, self.rho), float)
        px, pr = np.interp(self.s, S, X), np.interp(self.s, S, R)
        tx, tr = np.gradient(px, self.s), np.gradient(pr, self.s)
        mid = o.liner + 0.5 * self.h
        # length of the mid surface per hot wall length, from the smoothed wall direction
        k = np.ones(11) / 11
        ang = np.convolve(np.pad(np.arctan2(tr, tx), 5, mode="edge"), k, "valid")
        stretch = np.clip(1 - mid * np.gradient(ang, self.s), 0.2, 3.0)
        self.r_mid = pr + mid * np.cos(ang)
        g = stretch / self.L
        self.us = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(self.s))])
        self.dus = 1.0 / self.L
        self._sections()
        self._rings(X, R)
        self._map()

    # ------------------------------------------------------------------------------------------------------------- setup
    def _sections(self) -> None:
        o = self.options
        inside = (self.s >= 0) & (self.s <= self.length)
        target = 2 * np.pi * self.r_mid / self.L / o.multiple
        k = np.maximum(np.round(target[inside]), 1).astype(int)
        s = self.s[inside]
        # hysteresis: ignore changes that do not last for 1.5 transition widths
        cuts = [0, *(np.flatnonzero(np.diff(k)) + 1), len(k)]
        value = [int(k[c]) for c in cuts[:-1]]
        L = self.L[inside]
        while len(value) > 1:
            size = [(s[cuts[j + 1] - 1] - s[cuts[j]]) / L[cuts[j]] for j in range(len(value))]
            j = int(np.argmin(size))
            if size[j] >= 1.5 * o.transition:
                break
            j2 = j - 1 if j > 0 and (j == len(value) - 1 or size[j - 1] < size[j + 1]) else j + 1
            value.pop(j)
            cuts.pop(j if j2 > j else j) if 0 < j < len(cuts) - 1 else cuts.pop(1)
            j = 0
            while j < len(value) - 1:
                if value[j] == value[j + 1]:
                    value.pop(j + 1)
                    cuts.pop(j + 1)
                else:
                    j += 1
        self.cells_around = [v * o.multiple for v in value]
        self.borders = [float(s[c]) for c in cuts[1:-1]]
        self.border_widths = [float(o.transition * L[c]) for c in cuts[1:-1]]

    def _rings(self, X: np.ndarray, R: np.ndarray) -> None:
        """Ring centres (x, r), radius; outlet at the injector end, inlet at the nozzle exit."""
        o = self.options
        self.rings = []
        for end, rad in (("outlet", o.outlet_radius), ("inlet", o.inlet_radius)):
            # the 45 degree roof reaches sqrt(2) radii towards the nozzle exit
            xc = self.x0 + o.ring_wall + rad if end == "outlet" else self.x1 - o.end_wall - math.sqrt(2) * rad
            q = int(np.argmin(np.abs(X - xc)))
            slope = (R[q + 1] - R[q - 1]) / (X[q + 1] - X[q - 1])
            h = float(np.interp(np.interp(xc, X, self.wall[2]), self.s, self.h))
            rc = R[q] + (o.liner + h + o.outer_wall) * math.hypot(1, slope) + o.ring_offset * rad
            r_out = R[q] + (o.liner + h) * math.hypot(1, slope)
            count = max(1, int(2 * math.pi * r_out * o.window_fraction / o.window_width / o.multiple)) * o.multiple
            self.rings.append({"name": end, "x": float(xc), "r": float(rc), "radius": rad, "windows": count, "window_r": float(r_out),
                               "window_half": 0.7 * rad})
        out = self.rings[0]
        self.flange_r = out["r"] + out["radius"] + o.ring_wall + o.flange_width
        self.bolt_r = self.flange_r - 0.5 * o.flange_width
        self.r_max = max(self.flange_r, *(g["r"] + g["radius"] + o.ring_wall + 6.0 for g in self.rings))
        self.x_min = self.x0 - o.flange_thickness

    def _map(self) -> None:
        st = self.options.map_step
        X, R, S = self.wall
        self.gx = np.arange(self.x_min - 2, self.x1 + 2 + st, st)
        self.gr = np.arange(max(float(R[(self.x0 <= X) & (self.x1 >= X)].min()) - 3, 0), self.r_max + 2 + st, st)
        P = np.stack(np.meshgrid(self.gx, self.gr, indexing="ij"), -1).reshape(-1, 2)
        tree = cKDTree(np.column_stack([X, R]))
        j = np.clip(tree.query(P)[1], 1, len(X) - 2)
        best = np.full(len(P), np.inf)
        s, d = np.zeros(len(P)), np.zeros(len(P))
        for q in (j - 1, j):  # project on both neighbouring segments
            ex, er, ln = X[q + 1] - X[q], R[q + 1] - R[q], S[q + 1] - S[q]
            px, pr = P[:, 0] - X[q], P[:, 1] - R[q]
            t = np.clip((px * ex + pr * er) / ln**2, 0, 1)
            dist = np.hypot(px - t * ex, pr - t * er)
            side = np.sign(pr * ex - px * er)
            m = dist < best
            best[m], s[m], d[m] = dist[m], (S[q] + t * ln)[m], (side * dist)[m]
        shape = (len(self.gx), len(self.gr))
        self.map_s, self.map_d = s.reshape(shape), d.reshape(shape)

    # -------------------------------------------------------------------------------------------------------- evaluation
    def meridian(self, x: Any, r: Any) -> tuple[np.ndarray, np.ndarray]:
        """(s, d) by bilinear interpolation of the map."""
        st = self.options.map_step
        a = np.clip((np.asarray(x) - self.gx[0]) / st, 0, len(self.gx) - 1.000001)
        b = np.clip((np.asarray(r) - self.gr[0]) / st, 0, len(self.gr) - 1.000001)
        i, j = a.astype(int), b.astype(int)
        a, b = a - i, b - j
        out = []
        for m in (self.map_s, self.map_d):
            out.append((1 - a) * ((1 - b) * m[i, j] + b * m[i, j + 1]) + a * ((1 - b) * m[i + 1, j] + b * m[i + 1, j + 1]))
        return out[0], out[1]

    def _tab(self, s: np.ndarray, *tables: np.ndarray) -> list[np.ndarray]:
        ds = self.s[1] - self.s[0]
        a = np.clip((s - self.s[0]) / ds, 0, len(self.s) - 1.000001)
        i = a.astype(int)
        a = a - i
        return [(1 - a) * t[i] + a * t[i + 1] for t in tables]

    def lattice(self, s: Any, d: Any, r: Any, theta: Any) -> np.ndarray:
        """First-order signed distance of the unclipped lattice."""
        s, d, r, theta = np.broadcast_arrays(*(np.asarray(v, float) for v in (s, d, r, theta)))
        L, w, c, us = self._tab(s, self.L, self.w, self.c, self.us)
        un, turn = (d - self.options.liner) / L, theta / (2 * np.pi)

        def phi(cells: np.ndarray) -> np.ndarray:
            g, dd = level_set(un, cells * turn, us, 0.0), level_set(un, cells * turn, us, 1.0)
            return (1 - w) * g + w * dd

        N = np.array(self.cells_around, float)
        if self.borders:
            B, W = np.array(self.borders), np.array(self.border_widths)
            k = np.argmin(np.abs(s[..., None] - B), axis=-1) if len(B) > 1 else np.zeros(s.shape, int)
            t = np.clip((s - B[k]) / W[k] + 0.5, 0, 1)
            t = t * t * (3 - 2 * t)
            p = ((1 - t) * phi(N[k]) + t * phi(N[k + 1])) / np.sqrt((1 - t) ** 2 + t**2)
        else:
            p = phi(np.full(s.shape, N[0]))
        # gradient of phi is about 2 pi / L (1.0 to 1.3 for both types); a constant factor is enough for the sign and a safe march
        return (p - c) * L / (2 * np.pi * 1.2)

    def signed_distance(self, x: Any, y: Any, z: Any, lattice: bool = True) -> np.ndarray:
        """Whole part; x is the engine axis. ``lattice=False`` leaves the gap empty."""
        o = self.options
        x, y, z = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, z)))
        r, th = np.hypot(y, z), np.arctan2(z, y)
        s, d = self.meridian(x, r)
        (h,) = self._tab(s, self.h)
        core0, core1 = o.liner, o.liner + h
        top = core1 + o.outer_wall
        ends = np.maximum(self.x0 + o.end_wall - x, x - (self.x1 - o.end_wall))
        solid = np.maximum(np.maximum(-d, d - top), np.maximum(self.x_min - x, x - self.x1))
        core = np.maximum(np.maximum(core0 - d, d - core1), ends)
        cavity = core.copy()
        for g in self.rings:
            a, b = x - g["x"], r - g["r"]
            solid = np.minimum(solid, np.maximum.reduce([_teardrop(np.abs(a), b, g["radius"] + o.ring_wall), -d, x - self.x1, self.x_min - x]))
            if g["name"] == "outlet":  # no wedge-shaped void between ring, flange and outer wall
                solid = np.minimum(solid, np.maximum.reduce([a, self.x0 - x, b, -d]))
            ring = np.maximum(_teardrop(a, b, g["radius"]), top - d)
            # windows: slots with a pointed roof
            pitch = 2 * np.pi / g["windows"]
            tang = (th - pitch * np.round(th / pitch)) * g["window_r"]
            half, wr = g["window_half"], 0.5 * o.window_width
            axial = a - np.clip(a, -(half - wr), half - math.sqrt(2) * wr)
            window = np.maximum.reduce([_teardrop(axial, tang, wr), core1 - o.overlap - d, d - top - o.overlap])
            # ports with bosses, first port on +y
            step = 2 * np.pi / o.ports
            tp = th - step * np.round(th / step)
            across, out = r * np.sin(tp), r * np.cos(tp) - g["r"]
            pipe = _teardrop(a, across, g["radius"])
            reach = g["radius"] + o.ring_wall + 6.0
            boss = np.maximum.reduce([_teardrop(np.abs(a), across, g["radius"] + o.ring_wall), -out, out - reach, x - self.x1, self.x_min - x])
            solid = np.minimum(solid, boss)
            cavity = np.minimum.reduce([cavity, ring, window, np.maximum(pipe, -out)])
        # flange: from the hot wall outwards, upstream of the injector plane, closing the gap under the ring
        flange = np.maximum.reduce([-d, r - self.flange_r, self.x_min - x, x - self.x0])
        step = 2 * np.pi / o.bolts
        tb = th - step * (np.round(th / step - 0.5) + 0.5)
        hole = np.hypot(r * np.sin(tb), r * np.cos(tb) - self.bolt_r) - 0.5 * o.bolt_diameter
        flange = np.maximum(flange, -hole)
        solid = np.minimum(np.where(x < self.x0, np.maximum(solid, -hole), solid), flange)
        part = np.maximum(solid, -cavity)
        if not lattice:
            return np.clip(part, -2.0, 2.0)
        near = core < 2.0 + o.overlap
        lat = np.full(part.shape, 2.0)
        lat[near] = np.maximum(self.lattice(s[near], d[near], r[near], th[near]), core[near] - o.overlap)
        return np.clip(np.minimum(part, lat), -2.0, 2.0)

    # ---------------------------------------------------------------------------------------------------------------- files
    @classmethod
    def from_design(cls, path: str | Path, options: RocketExportOptions | None = None) -> RocketField:
        """Design JSON of ``voxlat.rocket.optimize.save_design``."""
        from voxlat.rocket import load_rocket_config
        from voxlat.rocket.nozzle import design_engine

        d = json.loads(Path(path).read_text(encoding="utf-8"))
        x = np.array(d["axial_position_m"])
        contour = design_engine(load_rocket_config())[2]
        f = {k: np.array(d["fields"][k]) * (1e3 if k in ("cell_size", "gap") else 1.0) for k in ("rho", "w", "cell_size", "gap")}
        return cls(1e3 * x, 1e3 * np.asarray(contour.radius(x)), f, options, label=Path(path).stem)

    def write(self, stem: str | Path, **build: Any) -> Path:
        """``stem.json`` (parameters) and ``stem.bin`` (float64 tables) for the C# exporter."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        tables = [self.L, self.w, self.c, self.us, self.h]
        with open(stem.with_suffix(".bin"), "wb") as fh:
            for t in (*tables, self.map_s, self.map_d):
                fh.write(np.ascontiguousarray(t, dtype="<f8").tobytes())
        doc = {"schema": SCHEMA, "label": self.label, "options": asdict(self.options), "x0": self.x0, "x1": self.x1, "x_min": self.x_min,
               "r_max": self.r_max, "flange_r": self.flange_r, "bolt_r": self.bolt_r, "s0": float(self.s[0]),
               "ds": float(self.s[1] - self.s[0]), "ns": len(self.s), "gx0": float(self.gx[0]), "nx": len(self.gx), "gr0": float(self.gr[0]),
               "nr": len(self.gr), "cells_around": self.cells_around, "borders": self.borders, "border_widths": self.border_widths,
               "rings": self.rings, "build": build}
        out = stem.with_suffix(".json")
        out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        return out

    def describe(self) -> dict[str, Any]:
        i = (self.s >= 0) & (self.s <= self.length)
        N = np.array(self.cells_around, float)
        k = np.searchsorted(self.borders, self.s[i]) if self.borders else np.zeros(i.sum(), int)
        stretch = 2 * np.pi * self.r_mid[i] / N[k] / self.L[i]
        return {"cells_around": self.cells_around, "borders_mm": self.borders, "circumferential_stretch": [float(stretch.min()), float(stretch.max())],
                "wall_length_mm": self.length, "cells_along": float(np.ptp(self.us[i])), "cells_across": [float((self.h / self.L)[i].min()),
                float((self.h / self.L)[i].max())], "flange_radius_mm": self.flange_r, "rings": self.rings}


def sector_mask(field: RocketField, voxel: float, *, x_range: tuple[float, float] | None = None, half_angle: float = math.pi / 12,
                centre: float = 0.0, d_max: float | None = None, block: int = 2_000_000) -> VoxelMask:
    """Voxelized wedge (rotated so that its centre lies on +y). Voxels outside the wedge or beyond ``d_max`` are empty."""
    x0, x1 = x_range or (field.x_min, field.x1)
    X, R, _ = field.wall
    sel = (x0 - 5 <= X) & (x1 + 5 >= X) & (field.x0 - 1 <= X) & (field.x1 + 1 >= X)
    r_hi = field.r_max if d_max is None else float(R[sel].max()) + d_max
    lo = np.array([x0, float(R[sel].min()) * math.cos(half_angle), -r_hi * math.sin(half_angle)])
    hi = np.array([x1, r_hi, r_hi * math.sin(half_angle)])
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    org = lo + 0.5 * voxel
    y, z = org[1] + voxel * np.arange(n[1]), org[2] + voxel * np.arange(n[2])
    Y, Z = np.meshgrid(y, z, indexing="ij")
    in2d = (np.abs(np.arctan2(Z, Y)) <= half_angle) & (np.hypot(Y, Z) <= r_hi)
    ys, zs = Y[in2d], Z[in2d]
    c, si = math.cos(centre), math.sin(centre)
    yw, zw = c * ys - si * zs, si * ys + c * zs
    solid = np.zeros(tuple(n), bool)
    m = max(1, block // max(len(ys), 1))
    for i in range(0, n[0], m):
        xs = org[0] + voxel * np.arange(i, min(i + m, n[0]))
        solid[i:i + m, in2d] = field.signed_distance(xs[:, None], yw[None], zw[None]) <= 0
    return VoxelMask(solid=solid, origin=tuple(float(v) for v in org), voxel=voxel,
                     frame={"axis": "x", "centre_deg": math.degrees(centre), "half_angle_deg": math.degrees(half_angle)},
                     meta={"design": field.label})


# ------------------------------------------------------------------------------------------------------------------- checks
def _periodic_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Face-connected components, periodic along the last axis."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lab, n = ndimage.label(mask)
    a, b = lab[..., 0], lab[..., -1]
    m = (a > 0) & (b > 0)
    g = coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(n + 1, n + 1))
    k, new = connected_components(g, directed=False)
    new = np.where(new == new[0], 0, new + 1)  # component of label 0 (background) stays 0
    return new[lab], k


def check_topology(field: RocketField, step: float = 0.1) -> dict[str, Any]:
    """Whole jacket gap: flow connection between both rings, trapped powder and loose solid.

    One period of 360/multiple degrees in the mapped coordinates (s, d, theta) with periodic faces. The map is continuous and
    one-to-one, so the topology is that of the real part; ``step`` is the grid step in mm (at the largest radius for theta).
    """
    o = field.options
    s = np.arange(0.5 * step, field.length, step)
    (h, xs) = field._tab(s, field.h, np.interp(field.s, field.wall[2], field.wall[0]))
    slope = np.gradient(np.interp(s, field.wall[2], field.wall[1]), s)
    nd = int(math.ceil((float(h.max()) + 0.6) / step))
    d = o.liner - 0.3 + (h[:, None] + 0.6) * (np.arange(nd) + 0.5) / nd  # 0.3 mm of both walls included
    rr = np.interp(s, field.wall[2], field.wall[1])[:, None] + d * np.sqrt(1 - slope[:, None] ** 2)
    x = xs[:, None] - d * slope[:, None]
    period = 2 * np.pi / o.multiple
    nt = int(math.ceil(period * float(field.r_mid[(field.s >= 0) & (field.s <= field.length)].max()) / step))
    th = (np.arange(nt) + 0.5) * period / nt
    core = (x > field.x0 + o.end_wall) & (x < field.x1 - o.end_wall) & (d > o.liner) & (d < o.liner + h[:, None])
    solid = np.ones((*d.shape, nt), bool)
    for i in range(0, len(s), 200):
        k = slice(i, i + 200)
        lat = field.lattice(np.broadcast_to(s[k, None, None], solid[k].shape), d[k][..., None], rr[k][..., None], th)
        solid[k] = (lat <= 0) | ~core[k][..., None]
    cell = step * step * (h[:, None, None] + 0.6) / nd / step * (rr[..., None] * period / nt)  # mm^3
    vol = np.broadcast_to(cell, solid.shape)
    fluid, _ = _periodic_components(~solid)
    ends = []
    for g in field.rings:
        top = (np.abs(x[:, -1] - g["x"]) < g["window_half"]) if g["name"] else None
        j = np.argmin(np.abs(d - (o.liner + h[:, None] - 0.5 * step)), axis=1)  # layer below the outer wall
        q = np.flatnonzero(top)
        ends.append(set(np.unique(fluid[q, j[q]])) - {0})
    main = ends[0] & ends[1]
    size = np.bincount(fluid.ravel(), weights=vol.ravel())
    ids = [i for i in np.flatnonzero(size) if i and i not in ends[0] | ends[1]]
    pockets = sorted((float(size[i]) for i in ids), reverse=True)
    sol, _ = _periodic_components(solid)
    fixed = set(np.unique(sol[:, 0])) | set(np.unique(sol[:, -1]))
    size_s = np.bincount(sol.ravel(), weights=vol.ravel())
    loose = sorted((float(size_s[i]) for i in np.flatnonzero(size_s) if i and i not in fixed), reverse=True)
    c3 = np.broadcast_to(core[..., None], solid.shape)
    per_s = (solid & c3).sum(axis=(1, 2)) / np.maximum(c3.sum(axis=(1, 2)), 1)
    m = core.any(axis=1)
    kernel = np.ones(max(3, int(3 * float(np.median(field.L)) / step)))
    smooth = np.convolve(np.where(m, per_s, 0), kernel, "same") / np.maximum(np.convolve(m.astype(float), kernel, "same"), 1)
    rho = np.convolve(np.where(m, field._tab(s, field.rho)[0], 0), kernel, "same") / np.maximum(np.convolve(m.astype(float), kernel, "same"), 1)
    err = (smooth - rho)[m]
    return {"step_mm": step, "connected": bool(main), "trapped_pockets": len(pockets), "largest_pockets_mm3": pockets[:5], "loose_pieces": len(loose),
            "largest_loose_mm3": loose[:5], "density_error_mean": float(err.mean()), "density_error_range": [float(err.min()), float(err.max())]}


def check_enclosed_voids(field: RocketField, step: float = 0.4) -> dict[str, Any]:
    """Voids of the whole part without a connection to the outside (the coolant passage is open through its ports). The lattice is left
    out: its own pores are the subject of ``check_topology`` and would need a much finer grid.

    Quarter turn from a port plane to the plane between two ports, on a cylindrical grid; the part is symmetric to both
    planes. ``step`` in mm, at the outer radius for the angle; smaller voids are missed."""
    from scipy import ndimage

    if field.options.ports != 2 or field.options.bolts % 4:
        raise NotImplementedError("the quarter model needs 2 ports and a multiple of 4 bolts")
    x = np.arange(field.x_min - 2 * step, field.x1 + 2 * step, step)
    r = np.arange(max(float(field.wall[1].min()) - 2, step), field.r_max + 2 * step, step)
    t = np.linspace(0, np.pi / 2, int(np.pi / 2 * field.r_max / step))
    y, z = r[:, None] * np.cos(t), r[:, None] * np.sin(t)
    void = np.stack([field.signed_distance(v, y, z, lattice=False) > 0 for v in x])
    lab, _ = ndimage.label(void)
    size = np.bincount(lab.ravel(), weights=np.broadcast_to(step * step * r[None, :, None] * (t[1] - t[0]), lab.shape).ravel())
    size[0] = 0
    size[np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, -1].ravel()]))] = 0
    found = []
    for k in np.argsort(size)[::-1][:5]:
        if size[k]:
            c = ndimage.center_of_mass(lab == k)
            found.append({"mm3_per_quarter": float(size[k]), "x": float(x[0] + c[0] * step), "r": float(r[0] + c[1] * step),
                          "theta_deg": float(np.degrees(c[2] * (t[1] - t[0])))})
    return {"step_mm": step, "count": int((size > 0).sum()), "largest": found}


def check_window(field: RocketField, s_mid: float, *, voxel: float = 0.07, cells: float = 5.0, wall_limit: float = 0.35, pore_limit: float = 0.5,
                 ) -> dict[str, Any]:
    """Minimum wall and flow throat in a piece of the gap ``cells`` long (voxels in real space), centred on arc length ``s_mid``."""
    from voxlat.export.checks import min_wall, throat
    from voxlat.export.sector import capped_edt

    o = field.options
    L, h, rm = (float(v[0]) for v in field._tab(np.array([s_mid]), field.L, field.h, field.r_mid))
    X, R, S = field.wall
    xa, xb = np.interp([s_mid - 0.5 * cells * L, s_mid + 0.5 * cells * L], S, X)
    xa, xb = max(xa, field.x0), min(xb, field.x1)
    half = 0.5 * cells * L / rm
    sel = (xa - 3 <= X) & (xb + 3 >= X)
    lo = np.array([xa, float(R[sel].min()) * math.cos(half), -(rm + 3) * math.sin(half)])
    hi = np.array([xb, float(R[sel].max()) + o.liner + h + 1.5, (rm + 3) * math.sin(half)])
    ax = [np.arange(a, b, voxel) + 0.5 * voxel for a, b in zip(lo, hi, strict=True)]
    x, y, z = ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :]
    r, th = np.hypot(y, z), np.arctan2(z, y)
    s, d = field.meridian(np.broadcast_to(x, np.broadcast_shapes(x.shape, r.shape)), np.broadcast_to(r, np.broadcast_shapes(x.shape, r.shape)))
    (hh,) = field._tab(s, field.h)
    keep = (d > 0) & (d < o.liner + hh + o.outer_wall) & (np.abs(th) < half)
    solid = np.zeros(s.shape, bool)
    b = np.broadcast_to
    solid[keep] = field.signed_distance(b(x, s.shape)[keep], b(y, s.shape)[keep], b(z, s.shape)[keep]) <= 0
    open_core = keep & (d > o.liner) & (d < o.liner + hh)
    # evaluation region: half a cell away from the cut faces, away from the windows
    edge = 0.6 * L
    ev = open_core & (np.abs(th) < half - edge / rm) & (x > xa + edge) & (x < xb - edge)
    for g in field.rings:
        ev &= ~((np.abs(x - g["x"]) < g["window_half"] + 0.5) & (d > o.liner + hh - wall_limit - 2 * voxel))
    full = solid | (~keep & (d <= o.liner + hh))  # below the liner counts as solid
    out: dict[str, Any] = {"s_mm": s_mid, "x_mm": float(np.interp(s_mid, S, X)), "cell_mm": L, "gap_mm": h, "voxel_mm": voxel}
    out.update(min_wall(full, voxel, ev, wall_limit, d_max=1.0))
    fluid = open_core & ~solid
    Df = capped_edt(fluid, voxel, 1.5)
    ds = 2.5 * voxel
    sa, sb = s[fluid].min(), s[fluid].max()
    margin = 0.4 * L  # start and end planes inside the piece
    out["throat_mm"] = throat(fluid, Df, voxel, fluid & (np.abs(s - sa - margin) < ds), fluid & (np.abs(s - sb + margin) < ds), d_max=2.5)
    out["density"] = float(solid[ev].mean())
    out["wall_ok"], out["pore_ok"] = bool(out["thin_voxels_at_limit"] == 0), bool(out["throat_mm"] >= pore_limit - 0.5 * voxel)
    out.pop("largest_thin_regions_index", None)
    return out


# ----------------------------------------------------------------------------------------------------------------------- C#
def probe_csharp(config: str | Path, points: Any) -> np.ndarray:
    """Signed distances (mm) of the C# implicit at N x 3 points; needs the built VoxLat.Export.Probe."""
    import subprocess
    import tempfile

    from voxlat.export.picogk import _probe_exe

    exe = _probe_exe()
    if exe is None:
        raise FileNotFoundError("build VoxLat.Export.Probe first (dotnet build -c Release)")
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "p.bin", Path(tmp) / "sd.bin"
        np.ascontiguousarray(points, dtype="<f8").tofile(a)
        cmd = ["dotnet", str(exe)] if exe.suffix == ".dll" else [str(exe)]
        subprocess.run([*cmd, "rocket", str(config), str(a), str(b)], check=True, capture_output=True, text=True)
        return np.fromfile(b, dtype="<f8")


def build_picogk(field: RocketField, stem: str | Path, *, voxel: float, sector_deg: float = 0.0, stl: bool = True, mask: bool = False,
                 x_range: tuple[float, float] | None = None, picogk_dir: str | None = None) -> dict[str, Any]:
    """Build the part (or a sector centred on +y) with PicoGK; writes ``stem.stl``, ``stem_mask.*`` and ``stem_report.json``."""
    from voxlat.export.picogk import DEFAULT_PICOGK_DIR, load_dotnet

    build = {"voxel": voxel, "sector_deg": sector_deg, "stl": float(stl), "mask": float(mask)}
    if x_range:
        build |= {"x_lo": x_range[0], "x_hi": x_range[1]}
    config = field.write(stem, **build)
    ns = load_dotnet(picogk_dir=picogk_dir or DEFAULT_PICOGK_DIR)
    return json.loads(str(ns.RocketBuilder.RunHeadless(str(config.resolve()), str(Path(stem).resolve()))))
