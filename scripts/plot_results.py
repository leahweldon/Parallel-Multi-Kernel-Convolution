"""Draws the README charts from the CSVs in results/. Needs matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PAPER, INK, MUTED, RULE = "#f4f0e6", "#1c1b19", "#7d7566", "#cdc5b3"
GOLD, SLATE = "#c9a227", "#3f5e73"
plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": RULE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
})


def read(name):
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


# 1. The 13 configurations from the 2024 report
rows = sorted(read("historical-benchmarks.csv"), key=lambda r: float(r["speedup_x"]))
labels = [f'{r["image_size"].replace("x", "×")}, k{r["kernel_order"]}, {int(r["channels"]):,} ch, {int(r["kernels"]):,} kernels'
          for r in rows]
values = [float(r["speedup_x"]) for r in rows]
fig, ax = plt.subplots(figsize=(10, 6.4), dpi=160)
bars = ax.barh(range(len(rows)), values, color=[GOLD if v == max(values) else SLATE for v in values], height=0.66)
ax.set_yticks(range(len(rows)), labels, fontsize=10)
ax.tick_params(axis="y", length=0, colors=INK)
ax.set_xlabel("Speed-up over the scalar reference")
ax.set_xlim(0, 110)
ax.xaxis.grid(True, color=RULE, linewidth=0.8)
ax.set_axisbelow(True)
for bar, v in zip(bars, values):
    ax.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}×", va="center", fontsize=10, color=INK)
ax.set_title("Speed-up on Trinity's multicore server, 2024: up to 98×", loc="left", fontsize=14, pad=12)
fig.tight_layout()
fig.savefig(OUT / "speedup-2024.png")
plt.close(fig)

# 2. Where the speed comes from: one thread against every core
rows = read("benchmark-2-core.csv")
cores = max(int(r["threads"]) for r in rows)
configs = []
for r in rows:
    key = f'{r["width"]}×{r["height"]}, k{r["kernel_order"]}\n{r["channels"]} ch, {r["kernels"]} kernels'
    if key not in configs:
        configs.append(key)
one = [float(r["speedup_x"]) for r in rows if int(r["threads"]) == 1]
many = [float(r["speedup_x"]) for r in rows if int(r["threads"]) == cores]
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
x = range(len(configs))
w = 0.36
b1 = ax.bar([i - w / 2 for i in x], one, w, color=SLATE, label="1 thread: SIMD and kernel repacking")
b2 = ax.bar([i + w / 2 for i in x], many, w, color=GOLD, label=f"{cores} threads: plus OpenMP")
for bars in (b1, b2):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.12, f"{bar.get_height():.1f}×",
                ha="center", fontsize=9.5, color=INK)
ax.set_xticks(list(x), configs, fontsize=9.5, color=INK)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Speed-up")
ax.yaxis.grid(True, color=RULE, linewidth=0.8)
ax.set_axisbelow(True)
ax.set_ylim(0, max(many) * 1.22)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
ax.set_title("Where the speed comes from, measured on a 2-core machine in 2026", loc="left", fontsize=14, pad=12)
fig.tight_layout()
fig.savefig(OUT / "speedup-breakdown.png")
plt.close(fig)
print(f"Charts written to {OUT}")
