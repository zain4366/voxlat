"""Studio pictures of the final jacket: path tracing of the export geometry itself (no mesh), metal with real reflections.

  python scripts/rocket_studio.py trace --shot peel --part 0 --spp 24 --width 1620   # sum of samples, results/studio_parts/
  python scripts/rocket_studio.py finish                                             # averages the parts, results/social/studio_*.jpg

The engine stands upright on the nozzle exit. Shots: peel (outer shell removed between the rings), lattice (close, same part),
cutaway (one quarter removed), section (close, cut face at the throat), heat (cutaway, simulated temperature of the inner wall).
"""

import argparse
import math
import shutil

import numpy as np
from joblib import Parallel, delayed
from rocket_social import DESIGN, OUT, T_HIGH, T_LOW, wall_temperature
from scipy.ndimage import distance_transform_edt, map_coordinates

from voxlat.utils import results_dir

PARTS = results_dir() / "studio_parts"
# azimuth (deg, the removed quarter is centred at 45), elevation (deg), centre (x, radius towards the camera), picture width (mm), focal length in picture widths, lens radius (mm)
SHOTS = {
    "peel": ("peel", 20, 12, (-58.0, 0.0), 262.0, 3.2, 0.0),
    "lattice": ("peel", 20, 16, (-6.0, 24.0), 48.0, 3.2, 2.2),
    "cutaway": ("quarter", 62, 14, (-58.0, 0.0), 262.0, 3.2, 0.0),
    "section": ("quarter", 74, 14, (2.0, 0.0), 20.0, 5.0, 0.5),
    "heat": ("quarter", 62, 14, (-58.0, 0.0), 262.0, 3.2, 0.0),
}
# the view of the film: engine axis horizontal, floating; azimuth, elevation, centre (x, y), width, focal length, lens
SIDE = {
    "side_peel": ("peel", -30, 21, (-58.0, 8.0), 345.0, 3.6, 0.0),
    "side_lattice": ("peel", -30, 21, (-14.0, 6.0), 122.0, 4.0, 0.6),
    "side_cutaway": ("quarter", -30, 21, (-58.0, 8.0), 345.0, 3.6, 0.0),
    "side_heat": ("quarter", -30, 21, (-58.0, 8.0), 345.0, 3.6, 0.0),
    "side_section": ("quarter", -14, 18, (0.0, 25.2), 17.0, 6.0, 0.35),
}
SKIN = 0.15  # mm removed below the shell; a thinner layer is taken for a surface by the ray march and closes the pores
WARM = np.array([0.93, 0.48, 0.30])
COPPER, CUT = np.array([0.93, 0.56, 0.40]), np.array([0.96, 0.64, 0.48])


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Scene:
    def __init__(self, f, shot):
        self.f = f
        side = shot in SIDE
        self.cut, az, el, (cx, cr), self.width, focal, self.lens = (SIDE if side else SHOTS)[shot]
        self.heat = wall_temperature() if "heat" in shot else None
        az, el = math.radians(az), math.radians(el)
        out = np.array([0.0, math.cos(az), math.sin(az)])
        self.back = math.cos(el) * out + math.sin(el) * np.array([-1.0, 0, 0])
        self.right = np.cross([-1.0, 0, 0], out)
        self.up = np.cross(self.back, self.right)
        self.out = out
        self.target = np.array([cx, 0, 0]) + cr * out
        if shot == "section":  # on the cut plane z = 0, y > 0
            self.target = np.array([cx, float(np.interp(cx, f.wall[0], f.wall[1])) + 3.2, 0.0])
        self.top = np.array([-1.0, 0, 0])  # world up
        if side:
            self.top = np.array([0, 1.0, 0])
            out = np.array([-math.sin(az), 0.0, math.cos(az)])
            self.back = math.cos(el) * out + math.sin(el) * self.top
            self.right = np.cross(self.top, out)
            self.up = np.cross(self.back, self.right)
            self.out = out
            self.target = np.array([cx, cr, 0.0])
        self.distance = focal * self.width
        self.eye = self.target + self.distance * self.back
        self.floor = np.inf if side else f.x1 + 0.02
        outlet, inlet = f.rings
        self.peel = (outlet["x"] + outlet["radius"] + 22.0, inlet["x"] - math.sqrt(2) * inlet["radius"] - 5.0)
        # free distance in the (x, r) plane, a lower bound of the distance in space
        self.h = 0.5
        self.gx = np.arange(f.x_min - 4, f.x1 + 4, self.h)
        self.gr = np.arange(0.0, f.r_max + 12, self.h)
        X, R = np.meshgrid(self.gx, self.gr, indexing="ij")
        full = np.zeros(X.shape, bool)
        for t in np.linspace(0, np.pi, 97):
            full |= f.signed_distance(X, R * np.cos(t), R * np.sin(t), lattice=False) < 0.6
        r = np.interp(X, f.wall[0], f.wall[1])
        full |= (R > r - 0.5) & (R < r + 6) & (X > f.x0) & (X < f.x1)
        self.free = distance_transform_edt(~full) * self.h

    def solid(self, q):
        x, y, z = q.T
        d = self.f.signed_distance(x, y, z)
        if self.cut == "quarter":
            return np.maximum(d, np.minimum(y, z))
        r = np.hypot(y, z)
        s, dist = self.f.meridian(x, r)
        (h,) = self.f._tab(s, self.f.h)
        slant = self.peel[0] + 0.35 * (q @ (self.right if self.top[0] else self.top))
        gone = np.maximum(np.maximum(self.f.options.liner + h - SKIN - dist, slant - x), x - self.peel[1])
        return np.maximum(d, -gone)

    def bound(self, q):
        """Safe step from the free distance map, also outside of it."""
        r = np.hypot(q[:, 1], q[:, 2])
        a, b = (q[:, 0] - self.gx[0]) / self.h, r / self.h
        inside = map_coordinates(self.free, [np.clip(a, 0, len(self.gx) - 1), np.clip(b, 0, len(self.gr) - 1)], order=1)
        ox = np.maximum(np.maximum(self.gx[0] - q[:, 0], q[:, 0] - self.gx[-1]), 0)
        return np.maximum(inside - 1.0, np.hypot(ox, np.maximum(r - self.gr[-1], 0)) - 0.5)

    def march(self, p, v, eps):
        """Distance to the first surface; inf = none, kind 1 part, 2 floor."""
        n = len(p)
        t, kind = np.zeros(n), np.zeros(n, int)
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = np.where(v[:, 0] > 1e-9, (self.floor - p[:, 0]) / v[:, 0], np.inf)
        tf[tf < 1e-6] = np.inf
        # nothing outside the bounding sphere
        c = np.array([0.5 * (self.gx[0] + self.gx[-1]), 0, 0])
        R = math.hypot(0.5 * (self.gx[-1] - self.gx[0]), self.gr[-1])
        b = np.einsum("ij,ij->i", p - c, v)
        disc = b * b - (np.einsum("ij,ij->i", p - c, p - c) - R * R)
        t1 = np.where(disc > 0, -b + np.sqrt(np.maximum(disc, 0)), -1.0)
        t = np.where(disc > 0, np.maximum(-b - np.sqrt(np.maximum(disc, 0)), 0), 0.0)
        stop = np.minimum(t1, tf)
        live = np.flatnonzero(t < stop)
        for _ in range(900):
            if not len(live):
                break
            q = p[live] + t[live, None] * v[live]
            d = self.bound(q)
            near = d < 1.0
            hit = np.zeros(len(live), bool)
            if near.any():
                dn = np.clip(0.6 * self.solid(q[near]), None, 1.2)
                e = eps[live[near]]
                hit[near] = dn < e
                d[near] = np.maximum(dn, 0.5 * e)
            kind[live[hit]] = 1
            t[live] += np.where(hit, 0, d)
            live = live[~hit]
            live = live[t[live] < stop[live]]
        floor = (kind == 0) & np.isfinite(tf)
        kind[floor], t[floor] = 2, tf[floor]
        return t, kind

    def normal(self, q, e):
        n = np.stack([self.solid(q + e * a) - self.solid(q - e * a) for a in np.eye(3)], -1)
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]

    def light(self, v):
        """Studio: large soft box left, narrow strip light right, overhead panel, weak warm and cool fill."""
        a, b, c = v @ self.right, v @ self.top, v @ self.out  # right, up, towards the camera
        w = np.zeros((len(v), 3)) + np.array([0.060, 0.064, 0.074]) * (1 + 0.8 * b)[:, None]

        def panel(direction, half_a, half_b, edge):
            d = np.array(direction, float) / np.linalg.norm(direction)
            s = np.cross([0, 1.0, 0], d) if abs(d[1]) < 0.9 else np.array([1.0, 0, 0])
            s /= np.linalg.norm(s)
            u = np.cross(d, s)
            m = np.stack([a, b, c], -1)
            z = m @ d
            front = z > 0.05
            z = np.maximum(z, 0.05)
            pa, pb = np.abs(m @ s / z), np.abs(m @ u / z)
            return (front * (1 - smooth(half_a - edge, half_a + edge, pa)) * (1 - smooth(half_b - edge, half_b + edge, pb)))[:, None]

        w += panel((-1.0, 0.45, 0.75), 0.55, 0.95, 0.18) * np.array([1.35, 1.31, 1.25])
        w += panel((1.0, 0.15, -0.15), 0.16, 1.3, 0.06) * np.array([2.0, 2.1, 2.3])
        w += panel((-0.75, 0.3, -1.0), 0.14, 1.2, 0.06) * np.array([1.7, 1.6, 1.5])
        w += panel((0.1, 1.0, 0.25), 0.8, 0.5, 0.2) * np.array([0.8, 0.8, 0.82])
        w += panel((0.75, 0.1, 1.0), 0.45, 0.6, 0.3) * np.array([0.40, 0.42, 0.48])
        if self.top[1]:  # floating engine: weak light from below
            w = 0.6 * w + panel((-0.35, -1.0, 0.7), 0.7, 0.5, 0.3) * np.array([0.22, 0.23, 0.27])
        return w

    def backdrop(self, u, v):
        g = np.exp(-(((u + 0.05) / 0.62) ** 2 + ((v - 0.10) / 0.75) ** 2))
        return np.array([0.010, 0.012, 0.016]) + g[:, None] * np.array([0.040, 0.047, 0.060])

    def sample(self, u, v, rng):
        """Colour of the rays through (u, v), in picture widths from the centre."""
        n = len(u)
        focus = self.target + self.width * (u[:, None] * self.right + v[:, None] * self.up)
        a, r = rng.uniform(0, 2 * np.pi, n), self.lens * np.sqrt(rng.uniform(0, 1, n))
        p = self.eye + (r * np.cos(a))[:, None] * self.right + (r * np.sin(a))[:, None] * self.up
        w = focus - p
        w /= np.linalg.norm(w, axis=1)[:, None]
        colour, weight = np.zeros((n, 3)), np.ones((n, 3))
        back = self.backdrop(u, v)
        ids = np.arange(n)
        eps = np.full(n, min(max(0.15 * self.width / 1600, 0.004), 0.03))
        for bounce in range(6):
            t, kind = self.march(p, w, eps[: len(p)])
            miss = kind == 0
            if bounce == 0:
                colour[ids[miss]] = back[ids[miss]]
            else:
                colour[ids[miss]] += weight[ids[miss]] * self.light(w[miss])
            k = ~miss
            p, w, t, kind, ids = p[k], w[k], t[k], kind[k], ids[k]
            if not len(p):
                break
            q = p + t[:, None] * w
            part = kind == 1
            nrm = np.tile([-1.0, 0, 0], (len(q), 1))
            e = min(max(0.4 * self.width / 1600, 0.008), 0.03)
            if part.any():
                nrm[part] = self.normal(q[part], e)
            flip = np.einsum("ij,ij->i", nrm, w) > 0
            nrm[flip] -= 2 * np.einsum("ij,ij->i", nrm, w)[flip, None] * w[flip]  # grazing rays only
            f0, rough = np.where(part[:, None], WARM if self.top[1] else COPPER, 0.045), np.where(part, 0.34, 0.20)
            if self.cut == "quarter":
                face = part & (np.minimum(q[:, 1], q[:, 2]) > -0.05)
            else:
                rr = np.hypot(q[:, 1], q[:, 2])
                s, d = self.f.meridian(q[:, 0], rr)
                face = part & (np.abs(d - self.f.options.liner - self.f._tab(s, self.f.h)[0] + SKIN) < 0.05)
            if not (self.top[1] and self.cut == "peel"):  # there the bare lattice keeps the colour of the part
                f0, rough = np.where(face[:, None], CUT, f0), np.where(face, 0.42, rough)
            if bounce == 0:  # the floor fades into the backdrop
                far = np.linalg.norm(q[:, 1:], axis=1)
                keep = np.where(part, 1.0, 1 - smooth(70, 330, far))
                colour[ids] += (1 - keep)[:, None] * back[ids]
                colour[ids] += (keep * ~part)[:, None] * 0.35 * back[ids]
                weight[ids] *= keep[:, None]
            view = -w
            diffuse = np.zeros(len(q), bool)
            if self.heat is not None:
                from matplotlib import colormaps

                rr = np.hypot(q[:, 1], q[:, 2])
                diffuse = part & ~face & (rr < np.interp(q[:, 0], self.f.wall[0], self.f.wall[1]) + 0.08) & (q[:, 0] > self.f.x0) & (q[:, 0] < self.f.x1)
                T = np.interp(q[:, 0], *self.heat)
                hue = colormaps["inferno"](0.12 + 0.85 * np.clip((T - T_LOW) / (T_HIGH - T_LOW), 0, 1))[:, :3] ** 2.2
                colour[ids[diffuse]] += weight[ids[diffuse]] * hue[diffuse] * 0.45  # readable in the shadow too
            # frame at the normal, visible normals of the GGX distribution
            h = np.where(np.abs(nrm[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
            t1 = np.cross(h, nrm)
            t1 /= np.linalg.norm(t1, axis=1)[:, None]
            t2 = np.cross(nrm, t1)
            al = rough**2
            vl = np.stack([np.einsum("ij,ij->i", view, b) for b in (t1, t2, nrm)], -1)
            vl[:, 2] = np.maximum(vl[:, 2], 1e-3)
            vh = np.stack([al * vl[:, 0], al * vl[:, 1], vl[:, 2]], -1)
            vh /= np.linalg.norm(vh, axis=1)[:, None]
            ln = np.hypot(vh[:, 0], vh[:, 1])
            b1 = np.where(ln[:, None] > 1e-6, np.stack([-vh[:, 1], vh[:, 0], 0 * ln], -1) / np.maximum(ln, 1e-6)[:, None], [[1.0, 0, 0]])
            b2 = np.cross(vh, b1)
            r, a = np.sqrt(rng.uniform(0, 1, len(q))), rng.uniform(0, 2 * np.pi, len(q))
            c1, c2 = r * np.cos(a), r * np.sin(a)
            sh = 0.5 * (1 + vh[:, 2])
            c2 = (1 - sh) * np.sqrt(np.maximum(1 - c1**2, 0)) + sh * c2
            m = c1[:, None] * b1 + c2[:, None] * b2 + np.sqrt(np.maximum(1 - c1**2 - c2**2, 0))[:, None] * vh
            m = np.stack([al * m[:, 0], al * m[:, 1], np.maximum(m[:, 2], 1e-6)], -1)
            m /= np.linalg.norm(m, axis=1)[:, None]
            vm = np.maximum(np.einsum("ij,ij->i", vl, m), 0)
            wl = 2 * vm[:, None] * m - vl
            g1 = 2 / (1 + np.sqrt(1 + al**2 * (wl[:, 0] ** 2 + wl[:, 1] ** 2) / np.maximum(wl[:, 2], 1e-4) ** 2))
            gain = (f0 + (1 - f0) * ((1 - vm) ** 5)[:, None]) * g1[:, None]
            if diffuse.any():
                k = int(diffuse.sum())
                r, a = np.sqrt(rng.uniform(0, 1, k)), rng.uniform(0, 2 * np.pi, k)
                wl[diffuse] = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r**2)], -1)
                gain[diffuse] = 0.9 * hue[diffuse]
            weight[ids] *= gain
            w = wl[:, :1] * t1 + wl[:, 1:2] * t2 + wl[:, 2:] * nrm
            w /= np.linalg.norm(w, axis=1)[:, None]
            k = (wl[:, 2] > 1e-3) & (weight[ids].max(1) > 0.01)
            p, w, ids = (q + 3 * e * nrm)[k], w[k], ids[k]
            eps = np.full(n, 0.01)
        return np.minimum(colour, 4.0)  # against single bright pixels


def trace(a, f=None):
    if f is None:
        from voxlat.export.rocket import RocketField

        f = RocketField.from_design(DESIGN)
    scene = Scene(f, a.shot)
    nx, ny = a.width, a.width if a.shot in SIDE and a.shot not in ("side_section", "side_lattice") else a.width * 5 // 4

    def tile(first, rows, k):
        rng = np.random.default_rng([a.part, first, k])
        x, y = np.meshgrid(np.arange(nx), np.arange(first, first + rows))
        x, y = x.ravel() + rng.uniform(0, 1, x.size), y.ravel() + rng.uniform(0, 1, y.size)
        return first, scene.sample(x / nx - 0.5, (0.5 * ny - y) / nx, rng).reshape(rows, nx, 3)

    total = np.zeros((ny, nx, 3))
    rows = max(8, 60000 // nx)
    todo = [(i, min(rows, ny - i), k) for k in range(a.spp) for i in range(0, ny, rows)]
    for first, c in Parallel(n_jobs=a.jobs, return_as="generator_unordered", batch_size=1)(delayed(tile)(*t) for t in todo):
        total[first : first + len(c)] += c
    PARTS.mkdir(parents=True, exist_ok=True)
    half = (total / a.spp).astype(np.float16)
    for k in range(3):
        np.savez_compressed(PARTS / f"{a.shot}_{a.part:02d}_{k}.npz", c=half[..., k], spp=a.spp)


def finish(a):
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    for shot in SHOTS | SIDE:
        files = sorted(PARTS.glob(f"{shot}_*_0.npz"))
        if not files:
            continue
        c = np.mean([np.stack([np.load(str(p)[:-5] + f"{k}.npz")["c"].astype(float) for k in range(3)], -1) for p in files], 0) * a.exposure
        c = np.clip(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), 0, 1)  # filmic curve
        c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
        noise = np.random.default_rng(0).uniform(-0.5, 0.5, c.shape)
        c = np.clip(255 * c + noise + 0.5, 0, 255).astype(np.uint8)
        try:  # weak filter against the last grain; it would smear the bare lattice
            if "peel" in shot or "lattice" in shot:
                raise ImportError
            import cv2

            c = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(c), None, 3, 5, 5, 15)
        except ImportError:
            print("not filtered")
        Image.fromarray(c).save(OUT / f"studio_{shot}.jpg", quality=95, subsampling=0)
        print(shot, len(files), "parts")
    shutil.rmtree(PARTS)


def scale(a):
    """Title and temperature scale on the heat picture."""
    from matplotlib import colormaps
    from PIL import Image, ImageDraw
    from rocket_social import GREY, WHITE, font

    im = Image.open(OUT / "studio_side_heat.jpg")
    k, d = im.width / 1080, ImageDraw.Draw(im)
    d.text((60 * k, 52 * k), "Hottest right at the throat", font=font(round(54 * k), True), fill=WHITE)
    d.text((60 * k, 124 * k), "Simulated temperature of the inner wall", font=font(round(29 * k)), fill=GREY)
    for i in range(round(500 * k)):
        d.line((290 * k + i, 980 * k, 290 * k + i, 1000 * k), fill=tuple(int(255 * v) for v in colormaps["inferno"](0.12 + 0.85 * i / (500 * k))[:3]))
    d.text((276 * k, 990 * k), f"{T_LOW:.0f} K", font=font(round(28 * k)), fill=WHITE, anchor="rm")
    d.text((804 * k, 990 * k), f"{T_HIGH:.0f} K", font=font(round(28 * k)), fill=WHITE, anchor="lm")
    im.save(OUT / "studio_side_heat_scale.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["trace", "finish", "scale"])
    ap.add_argument("--shot", choices=list(SHOTS | SIDE), default="peel")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--width", type=int, default=540)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--exposure", type=float, default=0.8)
    a = ap.parse_args()
    {"trace": trace, "finish": finish, "scale": scale}[a.command](a)
