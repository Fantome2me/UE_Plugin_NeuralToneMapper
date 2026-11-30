"""Colour split screen (r.NTMO.DebugView 22): picture on the left, reference on the right.

The right half is drawn from the MIRRORED screen position using the same mapping as view 14,
so pixel i of the left half and pixel i of the right half sample the SAME scene uv -- a paired
comparison at one exposure, which is the only way hue and brightness differences stay separable
on a map that has two exposure states.

    python chroma2.py c22.png [c22ue.png]

Reports, per luminance band of the reference:
  * level  = log2(picture / reference)              -- should already be ~0 (view 6)
  * hue    = chromaticity of picture vs reference   -- paired per pixel
and, with the optional plugin-off capture, the reference against Unreal itself, which is the
control: if the reference is faithful there, every hue error left on the left half is the
decoder's, and matching colour to the reference cannot invent anything.
"""
import sys
import numpy as np
from PIL import Image

W = np.array([0.2126, 0.7152, 0.0722])


def lin(a):
    a = a.astype(np.float64) / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def load(p):
    return lin(np.asarray(Image.open(p).convert("RGB")))


def chroma(rgb):
    s = rgb.sum(axis=2, keepdims=True)
    return np.where(s > 1e-9, rgb / np.maximum(s, 1e-9), 1.0 / 3.0)


def sat(rgb):
    hi = rgb.max(axis=2)
    lo = rgb.min(axis=2)
    return (hi - lo) / np.maximum(hi, 1e-9)


BANDS = [(0.0, 0.0005), (0.0005, 0.001), (0.001, 0.002), (0.002, 0.005), (0.005, 0.01),
         (0.01, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.30), (0.30, 1.01)]


def bands(a, b, a_name, b_name, band_on="a"):
    """Band the pair by a's luminance, then describe both sides inside each band."""
    ya = a @ W
    yb = b @ W
    ref = ya if band_on == "a" else yb
    ca, cb = chroma(a), chroma(b)
    sa, sb = sat(a), sat(b)
    print(f"  band          n      {a_name}Y     {b_name}Y   level     "
          f"{a_name} chroma            {b_name} chroma            "
          f"dR      dG      dB    dSat")
    for lo, hi in BANDS:
        m = (ref >= lo) & (ref < hi)
        n = int(m.sum())
        if n < 300:
            continue
        ma, mb = ya[m].mean(), yb[m].mean()
        c1, c2 = ca[m].mean(axis=0), cb[m].mean(axis=0)
        s1, s2 = sa[m].mean(), sb[m].mean()
        print(f"  {lo:.4f}..{hi:.4f} {n:8d} {ma:9.5f} {mb:9.5f} {np.log2(max(mb,1e-9)/max(ma,1e-9)):+7.3f}   "
              f"{c1[0]:.3f} {c1[1]:.3f} {c1[2]:.3f}      "
              f"{c2[0]:.3f} {c2[1]:.3f} {c2[2]:.3f}      "
              f"{c2[0]-c1[0]:+.3f} {c2[1]-c1[1]:+.3f} {c2[2]-c1[2]:+.3f} {(s2-s1)*100:+6.1f}%")


def main():
    shot = sys.argv[1]
    img = load(shot)
    h, w, _ = img.shape
    if w % 2:
        print("odd width"); return 1
    hw = w // 2
    L = img[:, :hw]          # finished picture
    R = img[:, hw:]          # reference, same scene uv as L

    print(f"{shot}  {w}x{h}   left=finished picture   right=reference (same scene uv)")
    print()
    bands(L, R, "pic", "ref", band_on="b")

    print()
    print(f"whole frame: level {np.log2(max((R@W).mean(),1e-9)/max((L@W).mean(),1e-9)):+7.3f} stops")
    print(f"mean chroma pic {chroma(L).reshape(-1,3).mean(axis=0)}")
    print(f"mean chroma ref {chroma(R).reshape(-1,3).mean(axis=0)}")

    if len(sys.argv) > 2:
        ue = load(sys.argv[2])
        if ue.shape != img.shape:
            print("second capture has a different size"); return 1
        U = ue[:, :hw]
        print()
        print(f"--- reference (right half) vs UNREAL ({sys.argv[2]}, left half) ---")
        print("    same scene uv, different process, so the exposure state is checked by the")
        print("    whole-frame level line below before any band is believed")
        print()
        bands(U, R, "ue", "ref", band_on="a")
        print()
        print(f"    whole-frame level ref/ue {np.log2(max((R@W).mean(),1e-9)/max((U@W).mean(),1e-9)):+7.3f} stops")
        print()
        print(f"--- picture (left half) vs UNREAL (left half) ---")
        print()
        bands(U, L, "ue", "pic", band_on="a")
        print()
        print(f"    whole-frame level pic/ue {np.log2(max((L@W).mean(),1e-9)/max((U@W).mean(),1e-9)):+7.3f} stops")
    return 0


if __name__ == "__main__":
    sys.exit(main())
