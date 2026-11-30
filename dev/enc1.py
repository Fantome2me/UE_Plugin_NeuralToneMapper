"""Which transfer function did the plugin actually write?

Every metric in this project linearises both screenshots with the sRGB inverse. If the plugin's
output encode is not sRGB, that inverse is wrong for its half of the comparison, and the error it
produces has a very specific shape: large in the darks, small in the mids, opposite in the
highlights -- which is exactly the "flatter than Unreal, lifted shadows, crushed highlights" that
has survived every tone-curve investigation.

This decodes the same plugin capture with each candidate encode and reports the metrics against
Unreal (always sRGB, because that is what the engine writes). The candidate that drives the error
to zero is the one the plugin is really using.

    python enc1.py <unreal.png> <plugin.png>
"""
import sys
import numpy as np
from PIL import Image

W = np.array([0.2126, 0.7152, 0.0722])

M1 = 2610.0 / 16384.0
M2 = 2523.0 / 4096.0 * 128.0
C1 = 3424.0 / 4096.0
C2 = 2413.0 / 4096.0 * 128.0
C3 = 2392.0 / 4096.0 * 128.0


def code(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float64) / 255.0


def srgb_inv(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gamma_inv(c, g):
    return np.power(np.maximum(c, 0.0), g)


def rec709_inv(c):
    return np.where(c < 0.081, c / 4.5, ((c + 0.099) / 1.099) ** (1.0 / 0.45))


def pq_inv(c):
    """ST2084 E' -> normalised luminance, rescaled so that 1.0 == the plugin's linear 1.0.

    The plugin encodes LinearColor*100 nits through ST2084, whose normalised output covers
    0..10000 nits. So E' decodes to (LinearColor*100)/10000 = LinearColor/100.
    """
    e = np.power(np.maximum(c, 0.0), 1.0 / M2)
    num = np.maximum(e - C1, 0.0)
    den = np.maximum(C2 - C3 * e, 1e-9)
    y = np.power(num / den, 1.0 / M1)
    return y * 100.0


CANDIDATES = [
    ("sRGB        ", srgb_inv),
    ("gamma 2.2   ", lambda c: gamma_inv(c, 2.2)),
    ("gamma 2.4   ", lambda c: gamma_inv(c, 2.4)),
    ("Rec.709     ", rec709_inv),
    ("PQ (ST2084) ", pq_inv),
]


def report(ue_lin, p_lin, name):
    ueY = ue_lin @ W
    pY = p_lin @ W
    r = np.log2(np.maximum(pY, 1e-9) / np.maximum(ueY, 1e-9))
    level = np.log2(pY.mean() / ueY.mean())
    m = (ueY >= 0.0005) & (ueY <= 0.01)
    dark = np.median(r[m]) if m.sum() > 100 else float("nan")
    rms = np.sqrt((r ** 2).mean())
    print(f"  {name}  level {level:+7.3f}   dark {dark:+7.3f}   RMS {rms:7.3f}")


def main():
    ue = srgb_inv(code(sys.argv[1]))
    pc = code(sys.argv[2])
    print(f"unreal {sys.argv[1]}   plugin {sys.argv[2]}")
    print("plugin capture decoded with each candidate transfer, Unreal always with sRGB:")
    for name, fn in CANDIDATES:
        report(ue, fn(pc), name)

    # Where the candidates disagree, so a win cannot be a coincidence of scale.
    ueY = ue @ W
    print("\n  pY / ueY per Unreal band, for the two most likely candidates:")
    print("  band            sRGB       gamma2.2   PQ")
    a = srgb_inv(pc) @ W
    b = gamma_inv(pc, 2.2) @ W
    d = pq_inv(pc) @ W
    for lo, hi in [(0.0005, 0.001), (0.001, 0.002), (0.002, 0.005), (0.005, 0.01),
                   (0.01, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 1.01)]:
        m = (ueY >= lo) & (ueY < hi)
        if m.sum() < 2000:
            continue
        print(f"  {lo:.4f}..{hi:.4f} {np.log2(a[m].mean()/ueY[m].mean()):+7.3f}   "
              f"{np.log2(b[m].mean()/ueY[m].mean()):+7.3f}   "
              f"{np.log2(d[m].mean()/ueY[m].mean()):+7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
