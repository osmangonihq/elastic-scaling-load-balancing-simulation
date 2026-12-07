# coding=utf-8
"""Compare the simulator against the measured queue and write the validation artefacts."""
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

rows = list(csv.DictReader(open(os.path.join(HERE, "validation_results.csv"))))
sigma = float(rows[0]["service_sigma"])
idle_mean = float(rows[0]["service_mean"])
CAL = 0.200          # service time measured under moderate load

out = []
for r in rows:
    lam = float(r["lambda"])
    sims = [sim.simulate(seed, policy="static", static_n=4, trace=[lam] * 10,
                         service_mean=CAL, sigma=sigma, horizon=30.0, dt=0.05)
            for seed in range(1, 11)]
    out.append({
        "lambda": lam,
        "measured_mean": float(r["measured_mean"]),
        "measured_p95": float(r["measured_p95"]),
        "measured_sla": float(r["measured_sla"]),
        "sim_mean": st.mean(s["mean_rt"] for s in sims),
        "sim_p95": st.mean(s["p95_rt"] for s in sims),
        "sim_sla": st.mean(s["sla_violation"] for s in sims),
    })

with open(os.path.join(HERE, "validation_comparison.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 200})
lam = [o["lambda"] for o in out]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
for ax, (mk, sk, lab) in zip(axes, [("measured_mean", "sim_mean", "Mean response time (s)"),
                                    ("measured_p95", "sim_p95", "P95 response time (s)")]):
    ax.plot(lam, [o[mk] for o in out], "o-", color="#A32B2B", lw=1.8, ms=5, label="Measured")
    ax.plot(lam, [o[sk] for o in out], "s--", color="#2E6DA4", lw=1.6, ms=4.5, label="Simulated")
    ax.set_xlabel("Offered load (jobs/s)")
    ax.set_ylabel(lab)
    ax.legend(frameon=False)
uns = [o for o in out if o["lambda"] <= 16]
m_mape = sum(abs(o["sim_mean"] - o["measured_mean"]) / o["measured_mean"] for o in uns) / len(uns)
p_mape = sum(abs(o["sim_p95"] - o["measured_p95"]) / o["measured_p95"] for o in uns) / len(uns)
axes[0].set_title("Mean: %.1f%% MAPE" % (m_mape * 100), fontsize=9)
axes[1].set_title("P95: %.1f%% MAPE" % (p_mape * 100), fontsize=9)
fig.suptitle("Model validation against a measured four-server queue", weight="bold", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig37_validation.png"), bbox_inches="tight")
print("wrote validation_comparison.csv and fig37_validation.png")
for o in out:
    print("lam=%4.1f  mean m/s %.3f/%.3f  p95 m/s %.3f/%.3f"
          % (o["lambda"], o["measured_mean"], o["sim_mean"], o["measured_p95"], o["sim_p95"]))
print("MAPE (lambda<=16): mean %.1f%%  p95 %.1f%%" % (m_mape * 100, p_mape * 100))
