"""Short film and pictures of the final jacket for a post: the printed geometry itself, traced from the same field as the STL.

  python scripts/rocket_social.py frames --part 0 --parts 12 [--every 1 --quality 2]   # clean frames, results/social_frames/
  python scripts/rocket_social.py stills --which hero                                  # hero | throat | heat
  python scripts/rocket_social.py film [--every 1]                                     # text, result card, mp4 (needs ffmpeg)

Storyboard at 24 frames per second: orbit, dive into the throat, way back with the simulated wall temperature, result card.
Temperatures: jacket model with the property correction x 0.76 that the conjugate CFD supports (Task R10).
"""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from voxlat.utils import results_dir

DESIGN = results_dir() / "rocket_designs" / "cfd_graded_knee.json"
FRAMES, OUT = results_dir() / "social_frames", results_dir() / "social"
SIZE, FPS = (1080, 1350), 24
ORBIT, DIVE, BACK, CARD = 150, 110, 80, 110  # frames
TRACED = ORBIT + DIVE + BACK
T_LOW, T_HIGH = 350.0, 650.0
BACKGROUND = np.array([0.035, 0.045, 0.06])


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def camera(i):
    """Azimuth, elevation (deg), picture width (mm), centre, share of the temperature colours."""
    middle, throat = np.array([-51.0, 14.0, 0.0]), np.array([0.0, 23.2, 0.0])
    wide, close = 330.0, 15.0
    if i < ORBIT:
        t = i / ORBIT
        return -62 + 40 * t, 14 + 8 * t, wide, middle, 0.0
    if i < ORBIT + DIVE:
        t = ease((i - ORBIT) / (0.8 * DIVE))  # rests at the end
        drift = 4 * (i - ORBIT) / DIVE
        return -22 + 6 * t + drift, 22 - 4 * t, wide * (close / wide) ** t, middle + (throat - middle) * (1 - (close / wide) ** t) / (1 - close / wide), 0.0
    t = ease((i - ORBIT - DIVE) / (0.75 * BACK))
    return -12 - 20 * t, 18 + 4 * t, close * (wide / close) ** t, throat + (middle - throat) * ((wide / close) ** t - 1) / (wide / close - 1), ease((i - ORBIT - DIVE) / (0.7 * BACK))


def wall_temperature():
    from voxlat.rocket.lattice_jacket import JacketOptions, LatticeDesign
    from voxlat.rocket.optimize import evaluate_design

    d = json.loads(DESIGN.read_text(encoding="utf-8"))["design"]
    d = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
    r = evaluate_design(LatticeDesign(**d), options=JacketOptions(stations=161, exponents=tuple(0.76 * e for e in JacketOptions().exponents)))
    i = np.argsort(r.x)
    print("wall temperature", r.hot_wall_temperature.min().round(), r.hot_wall_temperature.max().round())
    return r.x[i] * 1e3, r.hot_wall_temperature[i]


def trace(f, wall, view, size, quality):
    """Picture as an array (rows, columns, 3); sphere tracing with a quarter (y > 0, z > 0) cut away."""
    from matplotlib import colormaps

    az, el, extent, centre, heat = view
    az, el = math.radians(az), math.radians(el)
    look = np.array([math.sin(az) * math.cos(el), -math.sin(el), -math.cos(az) * math.cos(el)])
    right = np.cross(look, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    nx, ny = size[0] * quality, size[1] * quality
    pixel = extent / nx
    fine = min(max(pixel, 0.004), 0.06)
    key, rim = 0.45 * right - 0.65 * look + 0.65 * up, -0.8 * right + 0.25 * look + 0.45 * up
    key, rim = key / np.linalg.norm(key), rim / np.linalg.norm(rim)

    def solid(q):
        return np.maximum(f.signed_distance(q[:, 0], q[:, 1], q[:, 2]), np.minimum(q[:, 1], q[:, 2]))

    rows = []
    for first in range(0, ny, 150):
        u, v = np.meshgrid((np.arange(nx) + 0.5 - nx / 2) * pixel, (ny / 2 - np.arange(first, min(first + 150, ny)) - 0.5) * pixel)
        glow = np.exp(-((u / (0.75 * extent)) ** 2 + (v / (0.75 * extent)) ** 2)).ravel()
        image = BACKGROUND * (0.55 + 1.5 * glow[:, None])
        p = (centre + u[..., None] * right + v[..., None] * up - 200.0 * look).reshape(-1, 3)
        live, hit, depth = np.arange(len(p)), np.zeros(len(p), bool), np.zeros(len(p))
        for _ in range(700):
            q = p[live] + depth[live, None] * look
            r = np.hypot(q[:, 1], q[:, 2])
            far = np.maximum(np.maximum(r - f.r_max - 1, f.x_min - 1 - q[:, 0]), q[:, 0] - f.x1 - 1)
            far = np.maximum(far, np.minimum(q[:, 1], q[:, 2]) - 1)  # the removed quarter is empty
            d = np.where(far > 1, far, 0.0)
            near = far <= 1
            if near.any():
                d[near] = np.clip(0.55 * solid(q[near]), None, 1.5)
            done = near & (d < 0.3 * fine)
            hit[live[done]] = True
            depth[live] += np.where(done, 0.0, np.maximum(d, 0.3 * fine))
            live = live[~done & (depth[live] < 420)]
            if not len(live):
                break
        if hit.any():
            q = p[hit] + depth[hit, None] * look
            cut = np.minimum(q[:, 1], q[:, 2]) > -1.2 * fine
            n = np.stack([solid(q + e) - solid(q - e) for e in fine * np.eye(3)], -1)
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
            shadow = np.ones(len(q))  # darker in the pores and corners
            for a, weight in ((0.5, 0.30), (2.0, 0.30), (6.0, 0.15)):
                shadow -= weight * np.clip(1 - solid(q + a * n) / a, 0, 1)
            copper = np.where(cut[:, None], [0.99, 0.74, 0.56], [0.80, 0.44, 0.27])
            s = np.interp(q[:, 0], *wall)
            hot = np.hypot(q[:, 1], q[:, 2]) < np.interp(q[:, 0], f.wall[0], f.wall[1]) + 0.08
            hot &= (q[:, 0] > f.x0) & (q[:, 0] < f.x1) & ~cut
            colour = np.where(hot[:, None], (1 - heat) * copper + heat * colormaps["inferno"](0.12 + 0.85 * np.clip((s - T_LOW) / (T_HIGH - T_LOW), 0, 1))[:, :3], copper)
            diffuse = 0.33 + 0.72 * np.clip(n @ key, 0, 1) + 0.22 * np.clip(n @ rim, 0, 1) + 0.12 * np.clip(n @ up, 0, 1)
            diffuse = np.where(cut, np.maximum(diffuse, 0.78), diffuse)
            diffuse = np.where(hot, diffuse + heat * 0.35, diffuse)
            half = key - look
            half /= np.linalg.norm(half)
            half2 = rim - look
            half2 /= np.linalg.norm(half2)
            shine = 0.38 * np.clip(n @ half, 0, 1) ** 45 + 0.16 * np.clip(n @ half, 0, 1) ** 9 + 0.20 * np.clip(n @ half2, 0, 1) ** 25
            shine = np.where(hot, shine * (1 - 0.8 * heat), shine)
            c = colour * (diffuse * np.clip(shadow, 0.12, 1))[:, None] + np.array([1.0, 0.86, 0.72]) * (shine * np.clip(shadow, 0, 1))[:, None]
            image[hit] = c / (1 + 0.12 * c)
        rows.append(image.reshape(-1, nx, 3))
    a = np.clip(np.concatenate(rows), 0, 1)
    return a.reshape(size[1], quality, size[0], quality, 3).mean((1, 3))


def save(path, a):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, a.shape)  # against bands in the dark background
    Image.fromarray(np.clip(a * 255 + noise + 0.5, 0, 255).astype(np.uint8)).save(path, quality=97, subsampling=0)


def frames(a):
    from voxlat.export.rocket import RocketField

    f, wall = RocketField.from_design(DESIGN), wall_temperature()
    numbers = [i for i in range(0, TRACED, a.every)][a.part :: a.parts]
    Parallel(n_jobs=a.jobs, verbose=10)(delayed(lambda i: save(FRAMES / f"{i:04d}.jpg", trace(f, wall, camera(i), SIZE, a.quality)))(i) for i in numbers)


def stills(a):
    from voxlat.export.rocket import RocketField

    f, wall = RocketField.from_design(DESIGN), wall_temperature()
    view = {"hero": (-30, 21, 320.0, np.array([-51.0, 14.0, 0.0]), 0.0), "throat": (-14, 18, 15.0, np.array([0.0, 23.2, 0.0]), 0.0),
            "heat": (-30, 21, 320.0, np.array([-51.0, 14.0, 0.0]), 1.0)}[a.which]
    save(OUT / f"{a.which}.jpg", trace(f, wall, view, SIZE, a.quality))


def font(size, bold=False):
    from PIL import ImageFont

    for name in (("Inter-SemiBold", "Inter-Bold", "LiberationSans-Bold", "DejaVuSans-Bold") if bold else ("Inter-Regular", "LiberationSans-Regular", "DejaVuSans")):
        for path in sorted(Path("/usr/share/fonts").rglob(f"{name}.*")):
            return ImageFont.truetype(str(path), size)
    windows = Path("C:/Windows/Fonts") / ("seguisb.ttf" if bold else "segoeui.ttf")
    if windows.exists():
        return ImageFont.truetype(str(windows), size)
    import matplotlib

    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


WHITE, GREY, ORANGE, COPPER = (245, 246, 248), (165, 172, 182), (255, 159, 92), (112, 120, 132)


def result_card(t):
    """Bars of the coolest design with at most 10 bar of pressure drop; t from 0 to 1 lets them grow."""
    from PIL import Image, ImageDraw

    import pandas as pd

    table = pd.read_csv(results_dir() / "rocket_r7_table_cfd_property76.csv")
    table = table[(table.flow == 1) & (table.design == "coolest_10bar")].set_index("family").max_hot_wall_temperature
    names = (("c1_channels", "Milled channels"), ("graded", "Graded lattice (mine)"), ("c3_density", "Density-graded lattice"), ("c2_gyroid", "Uniform gyroid lattice"))
    im = Image.new("RGB", SIZE, tuple(int(255 * v) for v in BACKGROUND))
    d = ImageDraw.Draw(im)
    d.text((80, 150), "The milled channels won.", font=font(66, True), fill=WHITE)
    d.text((80, 252), "Hottest point of the chamber wall. Lower is better.", font=font(33), fill=GREY)
    for i, (key, name) in enumerate(names):
        y, value = 380 + 195 * i, float(table[key])
        grow = ease(1.6 * t - 0.2 * i)
        d.text((80, y), name, font=font(38, i < 2), fill=WHITE)
        d.rounded_rectangle((80, y + 62, 80 + max(8, 700 * grow * value / 722), y + 118), 8, fill=ORANGE if i == 0 else COPPER)
        if grow > 0.95:
            d.text((80 + 700 * value / 722 + 22, y + 64), f"{value:.0f} K", font=font(42, True), fill=WHITE)
    d.text((80, 1186), "Coolest design of each kind with up to 10 bar pressure drop.", font=font(29), fill=GREY)
    d.text((80, 1228), "5 kN methane-cooled engine. Simulation only, not fired.", font=font(29), fill=GREY)
    return im


def caption(im, i):
    from PIL import Image, ImageDraw
    from matplotlib import colormaps

    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    def text(lines, start, stop):
        a = ease((i - start) / 12) * ease((stop - i) / 12)
        if a > 0:
            d.text((80, 96), lines[0], font=font(60, True), fill=(*WHITE, int(255 * a)))
            d.text((80, 180), lines[1], font=font(35), fill=(*GREY, int(255 * a)))

    text(("Rocket chamber, lattice cooled", "5 kN methane engine, one quarter cut away"), 4, ORBIT + 10)
    text(("Methane flows through this", "Walls as thin as 0.36 mm"), ORBIT + 55, ORBIT + DIVE)
    start = ORBIT + DIVE + 46
    text(("Hottest right at the throat", "Simulated temperature of the inner wall"), start, TRACED + 30)
    a = ease((i - start) / 12)
    if a > 0:
        for k in range(500):
            c = colormaps["inferno"](0.12 + 0.85 * k / 499)[:3]
            d.line((290 + k, 1236, 290 + k, 1258), fill=(*(int(255 * v) for v in c), int(255 * a)))
        d.text((275, 1247), f"{T_LOW:.0f} K", font=font(30), fill=(*WHITE, int(255 * a)), anchor="rm")
        d.text((805, 1247), f"{T_HIGH:.0f} K", font=font(30), fill=(*WHITE, int(255 * a)), anchor="lm")
    return Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")


def film(a):
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    result_card(1.0).save(OUT / "result.png")
    if (OUT / "heat.jpg").exists():
        caption(Image.open(OUT / "heat.jpg"), TRACED).save(OUT / "heat.png")
        (OUT / "heat.jpg").unlink()
    if a.every > 1:  # preview: one sheet
        done = sorted(FRAMES.glob("*.jpg"))
        pictures = [caption(Image.open(p), int(p.stem)) for p in done] + [result_card(0.4), result_card(1.0)]
        n = math.ceil(len(pictures) / 6)
        sheet = Image.new("RGB", (6 * 432, n * 540))
        for k, p in enumerate(pictures):
            sheet.paste(p.resize((432, 540), Image.LANCZOS), (432 * (k % 6), 540 * (k // 6)))
        sheet.save(OUT / "preview.jpg", quality=90)
    else:
        work = FRAMES / "film"
        work.mkdir(exist_ok=True)
        last = None
        for i in range(TRACED + CARD):
            if i < TRACED:
                last = Image.open(FRAMES / f"{i:04d}.jpg")
                im = caption(last, i)
            else:
                k = i - TRACED
                im = result_card((k - 10) / 45)
                if k < 12:
                    im = Image.blend(caption(last, TRACED - 1), im, ease(k / 12))
            im.save(work / f"{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(work / "%04d.png"), "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "rocket_jacket.mp4")], check=True)
        print((OUT / "rocket_jacket.mp4").stat().st_size)
    shutil.rmtree(FRAMES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["frames", "stills", "film"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--quality", type=int, default=2, help="rays per pixel and direction")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--which", default="hero")
    a = ap.parse_args()
    {"frames": frames, "stills": stills, "film": film}[a.command](a)
