# coding=utf-8
"""Figure and table for the adaptive-headroom controller (E14, E15)."""
import csv
import importlib.util
import os
import statistics as st

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
spec = importlib.util.spec_from_file_location("sim", os.path.join(HERE, "final_report_simulation.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)

rows = list(csv.DictReader(open(os.path.join(HERE, "final_report_results.csv"))))


def a(exp, cfg, field):
    v = [float(r[field]) for r in rows if r["experiment"] == exp and r["configuration"] == cfg]
    return st.mean(v) if v else float("nan")


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 300,
                     "savefig.dpi": 300})

# ---------------- trajectory of rho on the 4x burst
r = sim.simulate(1, policy="adaptive", record=True)
rt = np.array(r["rho_trace"])
ser = sim.simulate(1, policy="adaptive", record=True)["series"]

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
ax = axes[0]
if len(rt):
    ax.step(rt[:, 0], rt[:, 1], where="post", color="#2E6DA4", lw=1.8)
ax.axhline(0.50, color="#2F7D4F", ls="--", lw=1.2, label="best fixed $\\rho^*$")
ax.set_ylim(0.3, 0.95)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Headroom budget $\\rho^*$")
ax.set_title("Adaptation on the 4x burst", fontsize=9)
ax.legend(frameon=False, fontsize=7)

ax = axes[1]
labels = ["4x burst", "flat", "typical", "flash"]
adapt = [a("E14_adaptive", "adaptive", "sla_violation") * 100,
         a("E15_trace_adaptive", "flat_adaptive", "sla_violation") * 100,
         a("E15_trace_adaptive", "median_adaptive", "sla_violation") * 100,
         a("E15_trace_adaptive", "flash_adaptive", "sla_violation") * 100]
fixed = [a("E14_adaptive", "fixed_0.70", "sla_violation") * 100,
         a("E15_trace_adaptive", "flat_fixed_0.70", "sla_violation") * 100,
         a("E15_trace_adaptive", "median_fixed_0.70", "sla_violation") * 100,
         a("E15_trace_adaptive", "flash_fixed_0.70", "sla_violation") * 100]
x = np.arange(len(labels))
ax.bar(x - 0.19, fixed, 0.36, color="#C0762A", label="fixed $\\rho^*=0.70$", edgecolor="black", lw=0.4)
ax.bar(x + 0.19, adapt, 0.36, color="#2F7D4F", label="adaptive", edgecolor="black", lw=0.4)
ax.axhline(5, color="black", ls=":", lw=1, label="5% target")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("SLA violations (%)")
ax.set_title("Same rule, four workloads", fontsize=9)
ax.legend(frameon=False, fontsize=7)

fig.suptitle("Adaptive headroom: one setting, no sweep", weight="bold", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig38_adaptive.png"), bbox_inches="tight")
print("wrote fig38_adaptive.png; final rho on burst = %.2f" % r["rho_final"])
