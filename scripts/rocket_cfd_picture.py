"""Picture of the conjugate throat simulation (Task R10): methane paths through the hot lattice.

  python scripts/rocket_cfd_picture.py [--width 1440]      # results/social/cfd_flow.png and cfd_slice.png

Metal: the geometry of the simulation, coloured with its temperature. Paths: integrated in the mean velocity field, coloured with the
speed. The simulated strip is one cell wide and periodic; the picture shows three of them side by side.
"""

import argparse
import json

import numpy as np
from rocket_social import GREY, OUT, WHITE, font
from scipy.ndimage import distance_transform_edt, map_coordinates

from voxlat.geometry.tpms import level_set, threshold_from_table
from voxlat.utils import results_dir

SOURCE = results_dir() / "rocket_cfd"
T_RANGE, V_RANGE = (250.0, 630.0), (0.0, 35.0)
REPEAT = 3


def load(name="r10_view_4"):
    case = json.loads((SOURCE / f"{name}.json").read_text(encoding="utf-8"))["case"]
    z = np.load(SOURCE / f"{name}_fields.npz")
    L = case["cell_size"]
    fluid, solid = z["fluid"], z["solid"]
    near = distance_transform_edt(~solid, return_distances=False, return_indices=True)
    metal = z["T"].astype(np.float32)[tuple(near)]
    near = distance_transform_edt(~fluid, return_distances=False, return_indices=True)
    speed = np.linalg.norm(z["U"].astype(np.float32), axis=-1)
    return case, L, z["origin"] / L, z["step"] / L, z["U"].astype(np.float32), fluid, metal, speed[tuple(near)]


def sampler(field, origin, step):
    """Linear interpolation at points in cell sizes, periodic in y."""

    def at(p):
        q = np.stack([p[..., 0], np.mod(p[..., 1], 1.0), p[..., 2]])
        q = (q - origin.reshape(3, *[1] * (p.ndim - 1))) / step.reshape(3, *[1] * (p.ndim - 1))
        return map_coordinates(field, q, order=1, mode="nearest")

    return at


def paths(U, fluid, origin, step, height, cells, inside, n=520, seed=1):
    """Path lines (points, speed) from the inlet through the field, second-order steps of 1/80 cell."""
    rng = np.random.default_rng(seed)
    u = [sampler(U[..., k], origin, step) for k in range(3)]
    velocity = lambda p: np.stack([f(p) for f in u], -1)  # noqa: E731
    p = np.column_stack([rng.uniform(0.03, height - 0.03, 40 * n), rng.uniform(-3, REPEAT + 3, 40 * n), np.full(40 * n, 0.12)])
    p = p[~inside(p) & (np.linalg.norm(velocity(p), axis=1) > 8)]
    keep = []  # evenly spread seeds
    for q in p:
        if all(np.hypot(q[0] - k[0], q[1] - k[1]) > 0.10 for k in keep):
            keep.append(q)
        if len(keep) == n:
            break
    p = np.array(keep)
    lines, alive = [[q] for q in p], np.ones(len(p), bool)
    h = 1 / 80
    for _ in range(1500):
        i = np.flatnonzero(alive)
        if not len(i):
            break
        v = velocity(p[i])
        v2 = velocity(p[i] + 0.5 * h * v / np.maximum(np.linalg.norm(v, axis=1), 1e-3)[:, None])
        s = np.linalg.norm(v2, axis=1)
        new = p[i] + h * v2 / np.maximum(s, 1e-3)[:, None]
        ok = (s > 0.8) & (new[:, 2] < cells - 0.08) & (new[:, 0] > 0) & (new[:, 0] < height) & ~inside(new)
        for k, q, good in zip(i, new, ok, strict=True):
            if good:
                lines[k].append(q)
        p[i[ok]] = new[ok]
        alive[i[~ok]] = False
    out = []  # only the parts inside the block
    for k in map(np.array, lines):
        within = (k[:, 1] > 0.02) & (k[:, 1] < REPEAT - 0.02)
        for run in np.split(np.arange(len(k)), np.flatnonzero(np.diff(within.astype(int))) + 1):
            if within[run[0]] and len(run) > 25:
                out.append(k[run])
    return out, velocity


def main():
    import pyvista as pv
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image, ImageDraw

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=1440)
    a = ap.parse_args()
    case, L, origin, step, U, fluid, metal, speed = load()
    height, plate, cells = case["gap"] / L, case["liner_thickness"] / L, case["cells"]
    c = float(threshold_from_table(case["w"], case["rho"]))
    level = lambda p: level_set(p[..., 0] + case["phase"], p[..., 1], p[..., 2], case["w"]) - c  # noqa: E731
    inside = lambda p: level(p) < 0  # noqa: E731
    # which side is metal: ask the field
    probe = np.random.default_rng(0).uniform([0.05, 0, 0.2], [height - 0.05, 1, cells - 0.2], (4000, 3))
    wet = sampler(fluid.astype(np.float32), origin, step)(probe) > 0.5
    share = (inside(probe) == ~wet).mean()
    print("agreement of geometry and field", share)
    sign = 1.0
    if share < 0.5:
        sign, share = -1.0, 1 - share
        inside = lambda p: level(p) > 0  # noqa: E731
    assert share > 0.95, share

    n = 72
    axes = [np.linspace(-plate - 2 / n, height + 2 / n, int((height + plate) * n) + 5), np.linspace(-2 / n, REPEAT + 2 / n, REPEAT * n + 5), np.linspace(-2 / n, cells + 2 / n, cells * n + 5)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    lattice = sign * level(P) / (2 * np.pi)
    body = np.minimum(np.maximum(lattice, P[..., 0] - height), P[..., 0])  # the plate is everything below 0
    box = np.maximum.reduce([-plate - P[..., 0], P[..., 0] - height, -P[..., 1], P[..., 1] - REPEAT, -P[..., 2], P[..., 2] - cells])

    # picture axes: flow to the right, hot wall below, strips towards the back
    def turn(p):
        return np.stack([p[..., 2], p[..., 1], p[..., 0]], -1)

    def surface(f):
        g = pv.ImageData(dimensions=(len(axes[2]), len(axes[1]), len(axes[0])), spacing=(axes[2][1] - axes[2][0], axes[1][1] - axes[1][0], axes[0][1] - axes[0][0]),
                         origin=(axes[2][0], axes[1][0], axes[0][0]))
        g["f"] = np.transpose(f, (2, 1, 0)).ravel(order="F")
        m = g.contour([0.0], scalars="f", method="flying_edges")
        p = m.points[:, ::-1]
        m.clear_data()
        m["T"] = metal_at(p)
        return m

    metal_at, speed_at = sampler(metal, origin, step), sampler(speed, origin, step)
    lines, velocity = paths(U, fluid, origin, step, height, cells, inside)
    print(len(lines), "paths, median length", np.median([len(k) for k in lines]))
    ice = LinearSegmentedColormap.from_list("ice", ["#0b3c8c", "#1f8fe0", "#5fe0f0", "#f2ffff"])

    def picture(kind):
        pl = pv.Plotter(off_screen=True, window_size=(2 * a.width, 2 * a.width), lighting="none")
        pl.set_background("#0a0e14", top="#1c2430")
        front = 0.0
        solid = np.maximum(np.maximum(body, box), np.where(P[..., 0] > 0, front - P[..., 1], -1.0))
        pl.add_mesh(surface(solid), scalars="T", cmap="inferno", clim=T_RANGE, show_scalar_bar=False, smooth_shading=True, split_sharp_edges=True, feature_angle=35,
                    ambient=0.42, diffuse=0.75, specular=0.25, specular_power=18)
        if kind == "flow":
            for k in lines:
                q = pv.lines_from_points(turn(k))
                q["speed"] = np.linalg.norm(velocity(k), axis=1)
                pl.add_mesh(q.tube(radius=0.014, n_sides=10), scalars="speed", cmap=ice, clim=V_RANGE, show_scalar_bar=False, smooth_shading=True, ambient=0.5, diffuse=0.6, specular=0.4)
        else:  # speed of the methane on the front face
            Q = np.stack(np.meshgrid(np.linspace(0, height, 6 * n), [0.004], np.linspace(0, cells, 4 * 5 * n), indexing="ij"), -1)
            g = pv.StructuredGrid(*np.moveaxis(turn(Q), -1, 0))
            g["speed"] = speed_at(Q).ravel(order="F")  # the metal in front hides the rest
            pl.add_mesh(g, scalars="speed", cmap=ice, clim=V_RANGE, show_scalar_bar=False, lighting=False)
        centre = np.array([0.5 * cells, 0.5 * REPEAT, 0.5 * (height - plate)])
        eye = centre + 13.5 * np.array([-0.42, -1.0, 0.52]) / np.linalg.norm([-0.42, -1.0, 0.52])
        pl.camera_position = [tuple(eye), tuple(centre), (0, 0, 1)]
        pl.camera.view_angle = 24.0
        for at, power in (((-6, -9, 10), 0.85), ((9, -5, 4), 0.35), ((2, 8, 8), 0.4)):
            pl.add_light(pv.Light(position=at, focal_point=tuple(centre), intensity=power, light_type="scene light"))
        pl.enable_ssao(radius=0.35, bias=0.01, kernel_size=128, blur=True)
        im = pl.screenshot(return_img=True)
        pl.close()
        return Image.fromarray(im).convert("RGB").resize((a.width, a.width), Image.LANCZOS)

    def label(im, title, line):
        k = a.width / 1080
        d = ImageDraw.Draw(im)
        d.text((60 * k, 52 * k), title, font=font(round(54 * k), True), fill=WHITE)
        d.text((60 * k, 124 * k), line, font=font(round(29 * k)), fill=GREY)
        for x0, name, cmap, (lo, hi), unit in ((60, "Metal temperature", colormaps["inferno"], T_RANGE, "K"), (580, "Methane speed", ice, V_RANGE, "m/s")):
            d.text((x0 * k, 926 * k), name, font=font(round(27 * k), True), fill=WHITE)
            for i in range(round(440 * k)):
                d.line((x0 * k + i, 968 * k, x0 * k + i, 988 * k), fill=tuple(int(255 * v) for v in cmap(i / (440 * k))[:3]))
            d.text((x0 * k, 996 * k), f"{lo:.0f}", font=font(round(25 * k)), fill=GREY)
            d.text(((x0 + 440) * k, 996 * k), f"{hi:.0f} {unit}", font=font(round(25 * k)), fill=GREY, anchor="ra")
        d.text((60 * k, 1036 * k), f"OpenFOAM simulation at the throat. Block {cells * L * 1e3:.1f} mm long, hot-gas side at the bottom.", font=font(round(23 * k)), fill=GREY)
        return im

    OUT.mkdir(parents=True, exist_ok=True)
    label(picture("flow"), "Inside the cooling lattice", "Methane winding through copper struts, heated from below").save(OUT / "cfd_flow.png")
    label(picture("slice"), "Inside the cooling lattice", "Cut through the hot wall and the lattice above it").save(OUT / "cfd_slice.png")


if __name__ == "__main__":
    main()
