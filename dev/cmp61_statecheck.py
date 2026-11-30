"""Score a batch of plugin captures against one Unreal capture.

Same definitions the project has used throughout, so numbers stay comparable across releases:

    level  = log2(mean(pluginY) / mean(ueY))                     whole frame
    dark   = median log2(pluginY / ueY) over ueY in [0.0005, 0.01]
    RMS    = sqrt(mean(log2(pluginY / ueY)^2))                   whole frame
    sat    = mean (max-min)/max, whole frame (ueY > 0.0005) and mid band (ueY > 0.01)
    hue    = mean chromaticity of each side, and the per-band delta the plugin carries

The first line of every block is the exposure state check: Main_Level comes in two clusters
0.63 stops apart and a cross-cluster pair fabricates an error of exactly that size.

    python cmp61.py A_ue.png A_c100.png A_c050.png A_c000.png
"""
import sys
import numpy as np
from PIL import Image

W = np.array([0.2126, 0.7152, 0.0722])
BANDS = [(0.0005, 0.001), (0.001, 0.002), (0.002, 0.005), (0.005, 0.01), (0.01, 0.02),
         (0.02, 0.05), (0.05, 0.10), (0.10, 0.30), (0.30, 1.01)]


def lin(p):
    a = np.asarray(Image.open(p).convert("RGB")).astype(np.float64) / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def chroma(rgb):
    s = rgb.sum(axis=2, keepdims=True)
    return np.where(s > 1e-9, rgb / np.maximum(s, 1e-9), 1.0 / 3.0)


def sat(rgb):
    hi = rgb.max(axis=2)
    return ((hi - rgb.min(axis=2)) / np.maximum(hi, 1e-9))


def main():
    ue = lin(sys.argv[1])
    ueY = ue @ W
    cu = chroma(ue)
    su = sat(ue)
    print(f"reference {sys.argv[1]}   meanY {ueY.mean():.5f}   "
          f"chroma {cu.reshape(-1,3).mean(axis=0)}")
    print()
    hdr = ("variant        level    dark     RMS   sat>5e-4  sat>0.01   "
           "chroma r/g/b                     dR      dB")
    print(hdr)
    print("-" * len(hdr))
    for p in sys.argv[2:]:
        pl = lin(p)
        if pl.shape != ue.shape:
            print(f"{p}: size mismatch"); continue
        pY = pl @ W
        # STATE CHECK FIRST. Main_Level is bimodal (its exposure lands in one of two
        # clusters about 0.63 stops apart, and the cluster is a property of the PROCESS, not of
        # the plugin). A cross-cluster pair therefore fabricates an error of exactly that size --
        # 1.1.63 and 1.1.64 both fell into this and had to be retracted. Any pair further apart
        # than STATE_TOLERANCE is reported as UNRELIABLE instead of as a result.
        # Measured, not guessed: two plugin-off captures in the same state (J_ue 0.02249,
        # M_man_ue2 0.02248) agree to 0.0006 stops, and two plugin-on captures in the same
        # state (M_man_p 0.03504, M_man_p2 0.03500) to 0.004. 0.15 was so loose it let
        # cross-state pairs through; 0.03 is six times the observed within-state spread.
        STATE_TOLERANCE = 0.03
        state = np.log2(pY.mean() / ueY.mean())
        r = np.log2(np.maximum(pY, 1e-9) / np.maximum(ueY, 1e-9))
        level = np.log2(pY.mean() / ueY.mean())
        m = (ueY >= 0.0005) & (ueY <= 0.01)
        dark = np.median(r[m]) if m.sum() > 100 else float("nan")
        rms = np.sqrt((r ** 2).mean())
        m1 = ueY > 0.0005
        m2 = ueY > 0.01
        cp = chroma(pl)
        sp = sat(pl)
        s1 = sp[m1].mean() - su[m1].mean()
        s2 = sp[m2].mean() - su[m2].mean()
        mc = cp.reshape(-1, 3).mean(axis=0)
        name = p.split("\\")[-1].replace(".png", "")
        verdict = "" if abs(state) <= STATE_TOLERANCE else "  <-- UNRELIABLE: cross-state pair"
        print(f"{name:12s} {level:+7.3f} {dark:+7.3f} {rms:7.3f}   "
              f"{s1*100:+7.1f}% {s2*100:+8.1f}%   "
              f"{mc[0]:.3f}/{mc[1]:.3f}/{mc[2]:.3f}   "
              f"{mc[0]-cu.reshape(-1,3).mean(axis=0)[0]:+.3f} "
              f"{mc[2]-cu.reshape(-1,3).mean(axis=0)[2]:+.3f}"
              f"  state {state:+.3f}{verdict}")

    # Per-band chromaticity, for the variants only where it differs.
    print()
    for p in sys.argv[2:]:
        pl = lin(p)
        pY = pl @ W
        cp = chroma(pl)
        name = p.split("\\")[-1].replace(".png", "")
        print(f"{name}: delta chromaticity by UE luminance band (plugin - Unreal)")
        for lo, hi in BANDS:
            m = (ueY >= lo) & (ueY < hi)
            if m.sum() < 2000:
                continue
            d = cp[m].mean(axis=0) - cu[m].mean(axis=0)
            lev = np.log2(pY[m].mean() / ueY[m].mean())
            print(f"   {lo:.4f}..{hi:.4f}  n={int(m.sum()):8d}  level {lev:+6.3f}  "
                  f"dR {d[0]:+.3f}  dG {d[1]:+.3f}  dB {d[2]:+.3f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
