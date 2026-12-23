// VoxLat-R Task R9 - build the rocket cooling jacket with PicoGK (headless): STL, voxel mask and JSON report.
// Input: <stem>.json + <stem>.bin written by voxlat/export/rocket.py. "build" holds voxel, sector_deg (0 = full),
// x_lo, x_hi (axial piece), stl, mask.

using System;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using System.Text.Json;
using PicoGK;

namespace VoxLat.Export
{
    /// <summary>The part rotated so that a sector is centred on +y; half angle below zero = full part.</summary>
    public sealed class RocketImplicit : IImplicit
    {
        private readonly RocketField m_f;
        private readonly double m_lo, m_hi;
        private readonly double m_sin, m_cos;
        private readonly bool m_sector;

        public RocketImplicit(RocketField f, double halfAngle, double xLo, double xHi)
        {
            m_f = f;
            m_lo = xLo;
            m_hi = xHi;
            m_sector = halfAngle > 0.0;
            m_sin = Math.Sin(halfAngle);
            m_cos = Math.Cos(halfAngle);
        }

        public float fSignedDistance(in Vector3 v)
        {
            double cut = Math.Max(m_lo - v.X, v.X - m_hi);
            if (m_sector)
                cut = Math.Max(cut, Math.Abs((double)v.Z) * m_cos - v.Y * m_sin);
            if (cut > 1.0)
                return (float)Math.Min(cut, 2.0);
            return (float)Math.Max(cut, m_f.SignedDistance(v.X, v.Y, v.Z));
        }
    }

    public static class RocketBuilder
    {
        public static string RunHeadless(string configPath, string outStem)
        {
            RocketField f = new RocketField(configPath);
            double G(string k, double dflt) => f.Build.TryGetProperty(k, out JsonElement e) ? e.GetDouble() : dflt;
            double h = G("voxel", 0.2), half = 0.5 * G("sector_deg", 0.0) * Math.PI / 180.0;
            double lo = G("x_lo", f.XMin), hi = G("x_hi", f.X1);
            using (Library lib = new Library((float)h))
            {
                Stopwatch sw = Stopwatch.StartNew();
                float R = (float)f.RMax + 1f, zr = half > 0.0 ? (float)(R * Math.Sin(half)) : R;
                float yLo = half > 0.0 ? 0f : -R;
                BBox3 box = new BBox3(new Vector3((float)lo - 1f, yLo, -zr - 1f), new Vector3((float)hi + 1f, R, zr + 1f));
                Voxels vox = new Voxels(new RocketImplicit(f, half, lo, hi), box);
                double tRender = sw.Elapsed.TotalSeconds;
                vox.CalculateProperties(out float volume, out BBox3 bb);
                int triangles = 0;
                if (G("stl", 1.0) > 0.0)
                {
                    Mesh msh = new Mesh(vox);
                    triangles = msh.nTriangleCount();
                    msh.SaveToStlFile(outStem + ".stl");
                }
                if (G("mask", 0.0) > 0.0)
                    WriteMask(vox, outStem + "_mask", h, f.Label);
                double[] b = { bb.vecMin.X, bb.vecMin.Y, bb.vecMin.Z, bb.vecMax.X, bb.vecMax.Y, bb.vecMax.Z };
                string report = JsonSerializer.Serialize(new
                {
                    design = f.Label, voxel_mm = h, sector_deg = 360.0 / Math.PI * half, volume_mm3 = volume, bbox_mm = b, triangles,
                    render_s = tRender, total_s = sw.Elapsed.TotalSeconds,
                }, new JsonSerializerOptions { WriteIndented = true });
                File.WriteAllText(outStem + "_report.json", report);
                return report;
            }
        }

        private static void WriteMask(Voxels vox, string stem, double h, string label)
        {
            vox.GetVoxelDimensions(out int x0, out int y0, out int z0, out int nx, out int ny, out int nz);
            Vector3 org = Library.vecVoxelsToMm(x0, y0, z0);
            ImageGrayScale img = new ImageGrayScale(nx, ny);
            MaskIO.Write(stem, nx, ny, nz, org.X, org.Y, org.Z, h, "{\"axis\": \"x\"}", "picogk", "raw", "{\"design\": " + MaskIO.Q(label) + "}",
                         (k, bits) =>
                         {
                             vox.GetVoxelSlice(k, ref img);  // rows run from y = max down (see JacketBuilder.WriteMask)
                             float[] v = img.m_afValues;
                             for (int row = 0; row < ny; row++)
                                 for (int x = 0; x < nx; x++)
                                     bits[(ny - 1 - row) * nx + x] = v[row * nx + x] <= 0f;
                         });
        }
    }
}
