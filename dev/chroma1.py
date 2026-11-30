"""Per-luminance-band chromaticity: where does the plugin's colour part company with Unreal's?

The level now matches (1.1.60), so any remaining difference in these tables is pure hue/chroma.
Bands are chosen on the UNREAL image's linear luma so that both sides are compared at the same
lightness -- which is the only way a colour difference and a brightness difference stay separable.

  C:\...\python.exe chroma1.py J_ue.png J_warm.png
"""
import sys
import numpy as np
from PIL import Image

def lin(a):
    a = a.astype(np.float64) / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)

def load(p):
    im = Image.open(p).convert("RGB")
    return lin(np.asarray(im)), im.size

W = np.array([0.2126, 0.7152, 0.0722])

def chroma(rgb, y):
    """Per-pixel chromaticity, normalised to unit luma: (r,y,b) shares that sum to 1."""
    s = rgb.sum(axis=2, keepdims=True)
    return np.where(s > 1e-9, rgb / np.maximum(s, 1e-9), 1.0 / 3.0)

BANDS = [
    ("0 .. 0.0005 ", 0.0, 0.0005),
    ("0.0005..0.001", 0.0005, 0.001),
    ("0.001..0.002 ", 0.001, 0.002),
    ("0.002..0.005 ", 0.002, 0.005),
    ("0.005..0.01  ", 0.005, 0.01),
    ("0.01..0.02   ", 0.01, 0.02),
    ("0.02..0.05   ", 0.02, 0.05),
    ("0.05..0.10   ", 0.05, 0.10),
    ("0.10..0.30   ", 0.10, 0.30),
    ("0.30..1.00   ", 0.30, 1.00),
]

def main():
    ue_p, p_p = sys.argv[1], sys.argv[2]
    ue, us = load(ue_p)
    p, ps = load(p_p)
    if us != ps:
        print("SIZE MISMATCH", us, ps)
        return 1
    ueY = ue @ W
    pY = p @ W
    cUe = chroma(ue, ueY)
    cP = chroma(p, pY)

    print(f"{ue_p}  vs  {p_p}     {us[0]}x{us[1]}")
    print()
    hdr = ("band            n      ueY      pY   level    "
           "ue(r,g,b) chromaticity      p(r,g,b)                     "
           "dR      dG      dB    dSat")
    print(hdr)
    print("-" * len(hdr))
    for name, lo, hi in BANDS:
        m = (ueY >= lo) & (ueY < hi)
        n = int(m.sum())
        if n < 200:
            print(f"{name}  {n:7d}   (too few)")
            continue
        mu = ueY[m].mean()
        mp = pY[m].mean()
        lev = np.log2(max(mp, 1e-9) / max(mu, 1e-9))
        cu = cUe[m].mean(axis=0)
        cp = cP[m].mean(axis=0)
        # saturation of each, per pixel
        su = ((ue[m].max(axis=1) - ue[m].min(axis=1)) / np.maximum(ue[m].max(axis=1), 1e-9)).mean()
        sp = ((p[m].max(axis=1) - p[m].min(axis=1)) / np.maximum(p[m].max(axis=1), 1e-9)).mean()
        print(f"{name} {n:7d}  {mu:7.5f} {mp:7.5f} {lev:+7.3f}   "
              f"{cu[0]:.3f} {cu[1]:.3f} {cu[2]:.3f}          "
              f"{cp[0]:.3f} {cp[1]:.3f} {cp[2]:.3f}         "
              f"{cp[0]-cu[0]:+.3f} {cp[1]-cu[1]:+.3f} {cp[2]-cu[2]:+.3f}  "
              f"{(sp-su)*100:+6.1f}%")

    # Overall, plus what the two frames look like as a whole.
    print()
    for tag, m in [("whole frame        ", ueY > -1),
                   ("ueY >= 0.0005      ", ueY >= 0.0005),
                   ("ueY >= 0.01        ", ueY >= 0.01),
                   ("ueY >= 0.05        ", ueY >= 0.05)]:
        if m.sum() < 200:
            continue
        mu, mp = ueY[m].mean(), pY[m].mean()
        su = ((ue[m].max(axis=1) - ue[m].min(axis=1)) / np.maximum(ue[m].max(axis=1), 1e-9)).mean()
        sp = ((p[m].max(axis=1) - p[m].min(axis=1)) / np.maximum(p[m].max(axis=1), 1e-9)).mean()
        cu, cp = cUe[m].mean(axis=0), cP[m].mean(axis=0)
        print(f"{tag} n={int(m.sum()):8d} level {np.log2(mp/mu):+7.3f}  "
              f"chroma ue {cu[0]:.3f}/{cu[1]:.3f}/{cu[2]:.3f}  "
              f"p {cp[0]:.3f}/{cp[1]:.3f}/{cp[2]:.3f}  sat {(sp-su)*100:+6.1f}%")
    return 0

if __name__ == "__main__":
    sys.exit(main())
