"""Task R0: recover the wall temperatures plotted in Haemisch et al. 2019 (Figs. 12-15).

The figures of the open-access PDF are vector drawings, so marker positions are read
from the path coordinates and calibrated on the grid lines (no manual reading).

  pip install pypdfium2
  python scripts/rocket_r0_digitize_haemisch.py path/to/JPP_Paper_Haemisch_2019.pdf

PDF: https://elib.dlr.de/131456/ (doi:10.2514/1.B37394). It is not stored in the repo.
Output: data/validation/haemisch2019_wall_temperature.csv
"""

from __future__ import annotations

import argparse
import ctypes

import numpy as np

from voxlat.utils import data_dir

BLACK, RED, GREEN, BLUE = (0, 0, 0), (255, 0, 0), (0, 128, 0), (0, 0, 255)
NAVY, PURPLE = (0, 0, 160), (128, 0, 128)
THERMOCOUPLES = (0.052, 0.085, 0.119, 0.152)  # m, Table 3

# figure: page index, plot frame (x0, y0, x1, y1) in pt, first grid x, last grid x in m,
#         {colour: (case, sector, marker)}; "up"/"down" are triangles, "sym" is symmetric
FIGURES = {
    12: (4, (336, 603, 495, 736), (0.05, 0.15), "T_hot_wall",
         {BLACK: ("b1", "Q1", "sym"), RED: ("b2", "Q1", "sym"), GREEN: ("b3", "Q1", "up"), BLUE: ("b4", "Q1", "down")}),
    13: (5, (71, 602, 272, 736), (0.05, 0.15), "T_hot_wall",
         {BLACK: ("y1", "Q1", "sym"), RED: ("y2", "Q1", "sym"), GREEN: ("y3", "Q1", "up"), BLUE: ("y4", "Q1", "down")}),
    14: (5, (71, 446, 272, 535), (0.05, 0.15), "T_hot_wall",
         {NAVY: ("c1", "Q1", "sym"), RED: ("c1", "Q2", "up"), PURPLE: ("c1", "Q4", "sym"), GREEN: ("c1", "Q3", "down")}),
    15: (5, (334, 630, 445, 729), (0.05, 0.20), "T5_structure",
         {NAVY: ("c1", "Q1", "sym"), RED: ("c1", "Q2", "up"), PURPLE: ("c1", "Q4", "sym"), GREEN: ("c1", "Q3", "down")}),
}
# legend entries that fall inside the frame of Fig. 13 (x > 200 pt and y < 650 pt)
LEGEND_BOX = {13: (200, 602, 272, 650)}


def paths(page):
    import pypdfium2.raw as r

    for o in page.get_objects(max_depth=4):
        if o.type != r.FPDF_PAGEOBJ_PATH:
            continue
        m = o.get_matrix()
        pts = []
        for k in range(r.FPDFPath_CountSegments(o.raw)):
            x, y = ctypes.c_float(), ctypes.c_float()
            r.FPDFPathSegment_GetPoint(r.FPDFPath_GetPathSegment(o.raw, k), x, y)
            pts.append((m.a * x.value + m.c * y.value + m.e, m.b * x.value + m.d * y.value + m.f))
        if not pts:
            continue
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        r.FPDFPath_GetDrawMode(o.raw, fill, stroke)
        rgba = [ctypes.c_uint() for _ in range(4)]
        (r.FPDFPageObj_GetFillColor if fill.value else r.FPDFPageObj_GetStrokeColor)(o.raw, *rgba)
        p = np.array(pts)
        yield len(p), bool(fill.value), tuple(v.value for v in rgba[:3]), p.min(axis=0), p.max(axis=0)


def digitize(pdf_path):
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_path)
    rows = []
    for fig, (page, (x0, y0, x1, y1), (g0, g1), quantity, series) in FIGURES.items():
        objs = [q for q in paths(doc[page]) if q[3][0] > x0 - 2 and q[4][0] < x1 + 55 and q[3][1] > y0 - 50 and q[4][1] < y1 + 2]
        grey = [q for q in objs if q[0] == 2 and not q[1] and q[2] in ((128, 128, 128), (204, 204, 204))]
        gx = sorted({round(float(q[3][0]), 2) for q in grey if q[4][0] - q[3][0] < 0.01 and q[4][1] - q[3][1] > 50})
        gy = sorted({round(float(q[3][1]), 2) for q in grey if q[4][1] - q[3][1] < 0.01 and q[4][0] - q[3][0] > 50})
        assert len(gy) == 6, (fig, gy)  # 200 ... 700 K
        kx = np.polyfit(gx, np.linspace(g0, g1, len(gx)), 1)
        ky = np.polyfit(gy, np.linspace(200.0, 700.0, 6), 1)
        assert np.abs(np.polyval(ky, gy) - np.linspace(200, 700, 6)).max() < 0.2
        seen = set()
        for n, filled, colour, lo, hi in objs:
            w, h = hi - lo
            if not (filled and n in (3, 4, 5, 13) and 2 < w < 5 and 2 < h < 5 and colour in series):
                continue
            cx, cy = (lo + hi) / 2
            case, sector, marker = series[colour]
            cy += {"sym": 0.0, "up": -h / 6, "down": h / 6}[marker]  # triangle centroid = data point
            box = LEGEND_BOX.get(fig)
            if not (x0 < cx < x1 and y0 < cy < y1) or (box and box[0] < cx < box[2] and cy < box[3]):
                continue
            key = (case, sector, round(cx, 1), round(cy, 1))
            if key in seen:
                continue
            seen.add(key)
            x = float(np.polyval(kx, cx))
            tc = min(THERMOCOUPLES, key=lambda t: abs(t - x))
            rows.append((fig, quantity, case, sector, round(x, 4), tc, round(float(np.polyval(ky, cy)), 1)))
    return sorted(rows, key=lambda q: (q[0], q[2], q[3], q[4]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    rows = digitize(ap.parse_args().pdf)
    out = data_dir() / "validation" / "haemisch2019_wall_temperature.csv"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Haemisch, Suslov & Oschwald 2019, doi:10.2514/1.B37394, Figs. 12-15 (vector paths, grid-line calibration)\n")
        fh.write("# T_hot_wall: hot-gas-side wall temperature from the authors' inverse method; T5_structure: thermocouple\n")
        fh.write("# 7.5 mm from the hot side. x_plot: abscissa as plotted; x_thermocouple: nearest Table 3 position. m, K.\n")
        fh.write("figure,quantity,case,sector,x_plot,x_thermocouple,T\n")
        for q in rows:
            fh.write(",".join(map(str, q)) + "\n")
    print(f"{len(rows)} points -> {out}")


if __name__ == "__main__":
    main()
