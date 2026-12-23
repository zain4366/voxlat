// VoxLat-R Task R9 - signed distance of the rocket cooling jacket (no PicoGK dependency).
// Line-by-line mirror of voxlat/export/rocket.py (RocketField), which holds the documentation. The tables are computed in
// Python and read from <stem>.bin; every evaluation happens here.

using System;
using System.IO;
using System.Text.Json;

namespace VoxLat.Export
{
    public sealed class RocketField
    {
        public struct Ring
        {
            public string Name;
            public double X, R, Radius, WindowR, WindowHalf;
            public int Windows;
        }

        private const double TwoPi = 2.0 * Math.PI;
        private static readonly double Sqrt2 = Math.Sqrt(2.0);
        private const double GAmp = 1.5;
        private static readonly double DAmp = Math.Sqrt(2.0);

        public readonly string Label;
        public readonly double X0, X1, XMin, RMax;
        public readonly Ring[] Rings;
        public readonly JsonElement Build;
        private readonly double m_flangeR, m_boltR, m_s0, m_ds, m_gx0, m_gr0, m_step;
        private readonly int m_ns, m_nx, m_nr;
        private readonly double m_liner, m_outer, m_endWall, m_ringWall, m_windowWidth, m_overlap, m_boltD;
        private readonly int m_ports, m_bolts;
        private readonly double[] m_cells, m_borders, m_widths;
        private readonly double[] m_L, m_w, m_c, m_us, m_h, m_mapS, m_mapD;

        public RocketField(string configPath)
        {
            JsonElement j = JsonDocument.Parse(File.ReadAllText(configPath)).RootElement;
            if (j.GetProperty("schema").GetString() != "voxlat-rocket-export/1")
                throw new InvalidDataException("not a rocket export file: " + configPath);
            Label = j.GetProperty("label").GetString() ?? "";
            Build = j.GetProperty("build");
            double D(string k) => j.GetProperty(k).GetDouble();
            JsonElement o = j.GetProperty("options");
            double O(string k) => o.GetProperty(k).GetDouble();
            X0 = D("x0"); X1 = D("x1"); XMin = D("x_min"); RMax = D("r_max");
            m_flangeR = D("flange_r"); m_boltR = D("bolt_r");
            m_s0 = D("s0"); m_ds = D("ds"); m_ns = j.GetProperty("ns").GetInt32();
            m_gx0 = D("gx0"); m_nx = j.GetProperty("nx").GetInt32();
            m_gr0 = D("gr0"); m_nr = j.GetProperty("nr").GetInt32();
            m_step = O("map_step"); m_liner = O("liner"); m_outer = O("outer_wall"); m_endWall = O("end_wall");
            m_ringWall = O("ring_wall"); m_windowWidth = O("window_width"); m_overlap = O("overlap"); m_boltD = O("bolt_diameter");
            m_ports = o.GetProperty("ports").GetInt32(); m_bolts = o.GetProperty("bolts").GetInt32();
            m_cells = Numbers(j.GetProperty("cells_around"));
            m_borders = Numbers(j.GetProperty("borders"));
            m_widths = Numbers(j.GetProperty("border_widths"));
            JsonElement rings = j.GetProperty("rings");
            Rings = new Ring[rings.GetArrayLength()];
            for (int i = 0; i < Rings.Length; i++)
            {
                JsonElement g = rings[i];
                Rings[i] = new Ring
                {
                    Name = g.GetProperty("name").GetString() ?? "", X = g.GetProperty("x").GetDouble(), R = g.GetProperty("r").GetDouble(),
                    Radius = g.GetProperty("radius").GetDouble(), Windows = g.GetProperty("windows").GetInt32(),
                    WindowR = g.GetProperty("window_r").GetDouble(), WindowHalf = g.GetProperty("window_half").GetDouble(),
                };
            }
            byte[] raw = File.ReadAllBytes(Path.ChangeExtension(configPath, ".bin"));
            if (raw.LongLength != 8L * (5L * m_ns + 2L * m_nx * m_nr))
                throw new InvalidDataException("table file has the wrong size");
            int pos = 0;
            double[] Take(int n)
            {
                double[] a = new double[n];
                Buffer.BlockCopy(raw, pos, a, 0, 8 * n);
                pos += 8 * n;
                return a;
            }
            m_L = Take(m_ns); m_w = Take(m_ns); m_c = Take(m_ns); m_us = Take(m_ns); m_h = Take(m_ns);
            m_mapS = Take(m_nx * m_nr); m_mapD = Take(m_nx * m_nr);
        }

        private static double[] Numbers(JsonElement a)
        {
            double[] v = new double[a.GetArrayLength()];
            for (int i = 0; i < v.Length; i++)
                v[i] = a[i].GetDouble();
            return v;
        }

        private static double Teardrop(double a, double b, double radius)
        {
            b = Math.Abs(b);
            return (a > b ? (a + b) / Sqrt2 : Math.Sqrt(a * a + b * b)) - radius;
        }

        private static double Max(double a, double b, double c) => Math.Max(a, Math.Max(b, c));

        private void Meridian(double x, double r, out double s, out double d)
        {
            double a = Math.Min(Math.Max((x - m_gx0) / m_step, 0.0), m_nx - 1.000001);
            double b = Math.Min(Math.Max((r - m_gr0) / m_step, 0.0), m_nr - 1.000001);
            int i = (int)a, j = (int)b;
            a -= i;
            b -= j;
            int q = i * m_nr + j, p = q + m_nr;
            s = (1 - a) * ((1 - b) * m_mapS[q] + b * m_mapS[q + 1]) + a * ((1 - b) * m_mapS[p] + b * m_mapS[p + 1]);
            d = (1 - a) * ((1 - b) * m_mapD[q] + b * m_mapD[q + 1]) + a * ((1 - b) * m_mapD[p] + b * m_mapD[p + 1]);
        }

        private void Index(double s, out int i, out double a)
        {
            a = Math.Min(Math.Max((s - m_s0) / m_ds, 0.0), m_ns - 1.000001);
            i = (int)a;
            a -= i;
        }

        private static double At(double[] t, int i, double a) => (1 - a) * t[i] + a * t[i + 1];

        /// <summary>Scaled level set of the unclipped lattice (negative = solid).</summary>
        private double Lattice(double s, double d, double theta)
        {
            Index(s, out int i, out double a);
            double L = At(m_L, i, a), w = At(m_w, i, a), c = At(m_c, i, a), us = At(m_us, i, a);
            double X = TwoPi * (d - m_liner) / L, Z = TwoPi * us;
            double sx = Math.Sin(X), cx = Math.Cos(X), sz = Math.Sin(Z), cz = Math.Cos(Z);
            double Phi(double cells)
            {
                double y = cells * theta, sy = Math.Sin(y), cy = Math.Cos(y);
                double G = sx * cy + sy * cz + sz * cx;
                double D = sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz;
                return (1 - w) / GAmp * G + w / DAmp * D;
            }
            double p;
            if (m_borders.Length == 0)
            {
                p = Phi(m_cells[0]);
            }
            else
            {
                int k = 0;
                for (int q = 1; q < m_borders.Length; q++)
                    if (Math.Abs(s - m_borders[q]) < Math.Abs(s - m_borders[k]))
                        k = q;
                double t = Math.Min(Math.Max((s - m_borders[k]) / m_widths[k] + 0.5, 0.0), 1.0);
                t = t * t * (3 - 2 * t);
                if (t <= 0.0)
                    p = Phi(m_cells[k]);
                else if (t >= 1.0)
                    p = Phi(m_cells[k + 1]);
                else
                    p = ((1 - t) * Phi(m_cells[k]) + t * Phi(m_cells[k + 1])) / Math.Sqrt((1 - t) * (1 - t) + t * t);
            }
            return (p - c) * L / (TwoPi * 1.2);
        }

        /// <summary>Signed distance of the whole part (mm, clamped to +-2); x = engine axis.</summary>
        public double SignedDistance(double x, double y, double z)
        {
            double r = Math.Sqrt(y * y + z * z), th = Math.Atan2(z, y);
            Meridian(x, r, out double s, out double d);
            Index(s, out int it, out double at);
            double core1 = m_liner + At(m_h, it, at), top = core1 + m_outer;
            double ends = Math.Max(X0 + m_endWall - x, x - (X1 - m_endWall));
            double axial0 = Math.Max(XMin - x, x - X1);
            double solid = Max(-d, d - top, axial0);
            double core = Max(m_liner - d, d - core1, ends);
            double cavity = core;
            foreach (Ring g in Rings)
            {
                double a = x - g.X, b = r - g.R;
                solid = Math.Min(solid, Max(Teardrop(Math.Abs(a), b, g.Radius + m_ringWall), -d, axial0));
                if (g.Name == "outlet")  // no wedge-shaped void between ring, flange and outer wall
                    solid = Math.Min(solid, Math.Max(Max(a, X0 - x, b), -d));
                double ring = Math.Max(Teardrop(a, b, g.Radius), top - d);
                double pitch = TwoPi / g.Windows;
                double tang = (th - pitch * Math.Round(th / pitch)) * g.WindowR;
                double wr = 0.5 * m_windowWidth;
                double axial = a - Math.Min(Math.Max(a, -(g.WindowHalf - wr)), g.WindowHalf - Sqrt2 * wr);
                double window = Max(Teardrop(axial, tang, wr), core1 - m_overlap - d, d - top - m_overlap);
                double step = TwoPi / m_ports;
                double tp = th - step * Math.Round(th / step);
                double across = r * Math.Sin(tp), outw = r * Math.Cos(tp) - g.R;
                double pipe = Teardrop(a, across, g.Radius);
                double reach = g.Radius + m_ringWall + 6.0;
                double boss = Math.Max(Max(Teardrop(Math.Abs(a), across, g.Radius + m_ringWall), -outw, outw - reach), axial0);
                solid = Math.Min(solid, boss);
                cavity = Math.Min(Math.Min(cavity, ring), Math.Min(window, Math.Max(pipe, -outw)));
            }
            double flange = Math.Max(Max(-d, r - m_flangeR, XMin - x), x - X0);
            double bs = TwoPi / m_bolts;
            double tb = th - bs * (Math.Round(th / bs - 0.5) + 0.5);
            double hx = r * Math.Sin(tb), hy = r * Math.Cos(tb) - m_boltR;
            double hole = Math.Sqrt(hx * hx + hy * hy) - 0.5 * m_boltD;
            flange = Math.Max(flange, -hole);
            if (x < X0)
                solid = Math.Max(solid, -hole);
            double part = Math.Max(Math.Min(solid, flange), -cavity);
            if (core < 2.0 + m_overlap)
                part = Math.Min(part, Math.Max(Lattice(s, d, th), core - m_overlap));
            return Math.Min(Math.Max(part, -2.0), 2.0);
        }
    }
}
