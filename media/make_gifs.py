"""Schematic trial animations for the multiped README.

Event times and geometry follow Table 1 and the virtual street figure of the paper:
braking onset 43 m before the first position at 5.76 s, standstill 3 m before it at 11.00 s,
drive-off at 14.00 s, passage of the first position at 9.58 s (non-yielding) or 14.92 s (yielding).
Speeds between these events are illustrative only.

Usage: uv run --with matplotlib --with pillow python media/make_gifs.py media
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle
from PIL import Image
import io

OUT = sys.argv[1]
FPS = 12
V = 50 / 3.6  # 13.89 m/s
CYAN = "#00FFFF"


def s_yielding(t):
    # approach: speed rises linearly from v0 to V over 0..5.76 s, covering 60 m
    v0 = 2 * 60 / 5.76 - V
    if t <= 5.76:
        return -103 + v0 * t + 0.5 * (V - v0) / 5.76 * t ** 2
    if t <= 11.0:
        # braking: v = V (1 - x)^p with x = (t - 5.76) / 5.24, covering 40 m
        p = V * 5.24 / 40 - 1
        x = (t - 5.76) / 5.24
        return -43 + V * 5.24 / (p + 1) * (1 - (1 - x) ** (p + 1))
    if t <= 14.0:
        return -3.0
    a = 2 * 3 / 0.92 ** 2  # reaches the first position at 14.92 s
    return -3 + 0.5 * a * (t - 14.0) ** 2


def s_non_yielding(t):
    T = 5.76
    v0 = 2 * (103 - V * (9.58 - T)) / T - V  # passes the first position at 9.58 s
    if t <= T:
        return -103 + v0 * t + 0.5 * (V - v0) / T * t ** 2
    return -103 + (v0 + V) / 2 * T + V * (t - T)


def ehmi_state(yielding, t):
    if yielding and 5.76 <= t < 14.0:
        return "yielding"
    return "steady"


def phase_text(yielding, t):
    if not yielding:
        return "Driving at 50 km/h, not slowing down" if t > 5.76 else "Approaching"
    if t < 5.76:
        return "Approaching"
    if t < 11.0:
        return "Braking (from 43 m before the first pedestrian)"
    if t < 14.0:
        return "Standing still, 3 m before the first pedestrian"
    return "Driving off"


def frame(yielding, t, s_fn, d=8.0):
    fig, ax = plt.subplots(figsize=(9, 2.9), dpi=100)
    fig.subplots_adjust(0, 0, 1, 1)
    xmin, xmax = -108, 14
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-4.2, 6.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    # road and pavement
    ax.add_patch(Rectangle((xmin, 0), xmax - xmin, 3.6, color="#5b5b5b", zorder=0))
    ax.add_patch(Rectangle((xmin, -2.0), xmax - xmin, 2.0, color="#d9d6cf", zorder=0))
    ax.plot([xmin, xmax], [3.6, 3.6], color="white", lw=1.2, ls=(0, (6, 6)), zorder=1)
    # event markers
    for sx, lab in [(-43, "braking onset (43 m)"), (-3, "standstill (3 m)")]:
        if yielding:
            ax.plot([sx, sx], [0, 3.6], color="#f2c14e", lw=1, ls="--", zorder=1)
            ax.text(sx, 4.0, lab, ha="center", va="bottom", fontsize=9, color="#444")
    # pedestrians (participant first, avatar d m further)
    k = (290 / 10.4) / (900 / (xmax - xmin))  # x/y pixel-scale ratio, keeps pedestrians round
    ax.add_patch(Ellipse((0, -0.9), 1.1 * k, 1.1, color="black", zorder=3))
    ax.add_patch(Ellipse((d, -0.9), 1.1 * k, 1.1, facecolor="white", edgecolor="black", lw=1.5, zorder=3))
    ax.text(1.5, -2.5, "participant", ha="right", va="top", fontsize=9)
    ax.text(d - 1.5, -2.5, "avatar", ha="left", va="top", fontsize=9)
    # car (front at x = s)
    s = s_fn(t)
    L, W = 4.4, 1.9
    car_y = 1.8
    ax.add_patch(FancyBboxPatch((s - L, car_y - W / 2), L, W, boxstyle="round,pad=0,rounding_size=0.5",
                                facecolor="#1f2d4d", edgecolor="black", lw=1, zorder=4))
    # eHMI light bar at the front (vertical strip, seen from above)
    state = ehmi_state(yielding, t)
    bar_x = s - 0.25
    n = 8
    seg = W / n
    if state == "steady":
        lit = set(range(n))
    else:
        m = int((t * 6) % (n // 2 + 1))  # inward sweep from both ends
        lit = {i for i in range(n) if i < m or i >= n - m}
    for i in range(n):
        ax.add_patch(Rectangle((bar_x, car_y - W / 2 + i * seg), 0.35, seg * 0.85,
                               color=CYAN if i in lit else "#2b3b55", zorder=5))
    # header
    ax.text(xmin + 1, 5.9, f"t = {t:5.2f} s", fontsize=11, family="monospace", va="top")
    ax.text(xmin + 22, 5.9, phase_text(yielding, t), fontsize=11, va="top")
    ax.text(xmax - 1, 5.9, "eHMI: " + ("animation (yielding)" if state == "yielding" else "steady"),
            fontsize=10, va="top", ha="right", color="#007b7b")
    ax.text(xmax - 1, -4.1, "Schematic, not to scale. Participant first, 8 m apart. Event times from Table 1 of the paper",
            fontsize=8, ha="right", va="bottom", color="#777")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64)


def make(name, yielding, t_end, s_fn):
    ts = np.arange(0, t_end, 1 / FPS)
    frames = [frame(yielding, t, s_fn) for t in ts]
    frames += [frames[-1]] * FPS  # hold 1 s
    frames[0].save(f"{OUT}/{name}.gif", save_all=True, append_images=frames[1:],
                   duration=int(1000 / FPS), loop=0, optimize=True)


make("trial_yielding_ehmi", True, 16.2, s_yielding)
make("trial_non_yielding_ehmi", False, 10.6, s_non_yielding)
print(s_yielding(5.76), s_yielding(11), s_yielding(14.92), s_non_yielding(9.58))
