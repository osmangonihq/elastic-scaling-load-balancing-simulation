# coding=utf-8
"""
Fixed-step stochastic simulation of an elastic, load-balanced web tier.

Model corrections relative to the first version (all reported numbers regenerate):
  * utilisation is the true busy-time fraction, not a capped mean backlog;
  * the lognormal service time is mean-preserving: mu = ln(E[S]) - sigma^2/2;
  * the controller sees *measured* arrivals per monitoring window, not the true rate;
  * the cooldown enforces tau >= m + d;
  * cost bills every provisioned replica, including those still starting;
  * independent RNG streams for arrivals, service times and balancer choices;
  * response times are stored in arrival order (no sorted-subset artefacts).

Experiment groups:
  E1  scaling policy comparison         E2  load balancer comparison
  E3  burst intensity                   E4  monitoring interval
  E5  startup delay                     E6  service-time variability
  E7  headroom target rho*              E8  forecast ablation
  E9  burst x rho* surface              E10 step-size sensitivity
  E11 static replica sweep
"""
import csv
import math
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- parameters
T = 600.0
DT = 0.5
LAMBDA_BASE = 8.0
BURST = 4.0
SERVICE_MEAN = 0.18
SERVICE_SIGMA = 0.35
SLA = 0.5
MONITOR = 10.0
COOLDOWN = 20.0
STARTUP = 15.0
UTIL_HIGH = 0.70
UTIL_LOW = 0.30
MIN_INST, MAX_INST = 1, 12
STATIC_N = 4
COST_PER_HOUR = 0.15
SEEDS = list(range(1, 31))          # 30 independent replications


def load_traces():
    path = os.path.join(HERE, "traces.csv")
    traces = {}
    if not os.path.exists(path):
        return traces
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            traces.setdefault(r["trace"], []).append(float(r["rate_req_s"]))
    return traces


def workload_rate(t):
    if t < 120:
        return LAMBDA_BASE
    if t < 180:
        return LAMBDA_BASE + (BURST - 1) * LAMBDA_BASE * (t - 120) / 60.0
    if t < 360:
        return BURST * LAMBDA_BASE
    if t < 420:
        return BURST * LAMBDA_BASE - (BURST - 1) * LAMBDA_BASE * (t - 360) / 60.0
    return LAMBDA_BASE


def simulate(seed, policy="static", lb="least_connections", burst=BURST,
             static_n=STATIC_N, monitor=None, startup=None, sigma=None,
             target_util=None, forecast="trend", dt=None, record=False,
             trace=None, horizon=None, service_mean=None,
             sla_target=0.05, gamma=0.50, rho_init=0.70, adapt_every=1):
    dt = dt or DT
    Tsim = horizon or T
    rng_arr = np.random.default_rng(seed * 3 + 1)
    rng_svc = np.random.default_rng(seed * 3 + 2)
    rng_lb = np.random.default_rng(seed * 3 + 3)

    mon = monitor or MONITOR
    start = startup or STARTUP
    sig = sigma or SERVICE_SIGMA
    smean = service_mean or SERVICE_MEAN
    rho = target_util or UTIL_HIGH
    tau = max(COOLDOWN, mon + start)          # enforces tau >= m + d
    mu_ln = math.log(smean) - 0.5 * sig * sig   # mean-preserving lognormal

    steps = int(Tsim / dt)
    mon_steps = max(1, int(round(mon / dt)))
    n_inst = static_n if policy == "static" else 3

    work = np.zeros(MAX_INST)
    ready = np.zeros(MAX_INST, dtype=bool)
    ready[:n_inst] = True
    ready_at = np.full(MAX_INST, -1.0)
    rr = 0
    last_scale = -tau
    observed_rates = []
    window_arrivals = 0.0

    resp = []
    series = []
    win_resp = []
    busy_seconds = 0.0        # whole-run accumulators (reporting)
    ready_seconds = 0.0
    provisioned_seconds = 0.0
    win_busy = 0.0            # per-window accumulators (control signal)
    win_ready = 0.0
    win_total = 0
    win_viol = 0
    rho_adapt = rho_init
    mon_count = 0
    rho_trace = []

    for k in range(steps):
        t = k * dt
        if trace is not None:
            rate = float(np.interp(t, np.linspace(0.0, Tsim, len(trace)), trace))
        else:
            rate = workload_rate(t * (T / Tsim)) * (burst / BURST)
        arrivals = int(rng_arr.poisson(rate * dt))
        window_arrivals += arrivals

        # ---- monitoring instant: record, then decide
        if k % mon_steps == 0 and t > 0:
            measured = window_arrivals / mon          # what an operator could observe
            window_busy = win_busy / max(win_ready, 1e-9)
            if record:
                wr = np.array(win_resp) if win_resp else np.array([0.0])
                series.append((t, float(np.mean(wr)), window_busy, float(n_inst),
                               float(np.mean(wr > SLA)), measured))
                win_resp = []
            win_busy = 0.0
            win_ready = 0.0
            window_arrivals = 0.0
        if k % mon_steps == 0 and policy != "static" and t > 0:
            observed_rates.append(measured)
            desired = n_inst
            if policy == "reactive":
                if window_busy > UTIL_HIGH and n_inst < MAX_INST and t - last_scale >= tau:
                    desired = n_inst + 1
                elif window_busy < UTIL_LOW and n_inst > MIN_INST and t - last_scale >= tau:
                    desired = n_inst - 1
            elif policy == "hpa":
                ratio = window_busy / UTIL_HIGH
                if abs(ratio - 1.0) > 0.10 and t - last_scale >= tau:
                    desired = int(math.ceil(n_inst * ratio))
                    desired = max(MIN_INST, min(MAX_INST, desired))
            elif policy == "adaptive":
                # self-tuning headroom: integrate the violation-rate error
                mon_count += 1
                if mon_count >= adapt_every and t > 2 * mon:
                    v = win_viol / max(win_total, 1)
                    err = v - sla_target
                    if abs(err) > 0.01:          # deadband
                        rho_adapt = min(0.90, max(0.30, rho_adapt - gamma * err))
                    win_total = 0
                    win_viol = 0
                    mon_count = 0
                if record:
                    rho_trace.append((t, rho_adapt, window_busy,
                                      win_viol / max(win_total, 1)))
                predicted = observed_rates[-1] if observed_rates else measured
                required = int(math.ceil(predicted * smean / max(rho_adapt, 0.2)))
                required = max(MIN_INST, min(MAX_INST, required))
                if t - last_scale >= tau:
                    desired = required
            elif policy == "predictive":
                if forecast == "naive" or len(observed_rates) < 3:
                    predicted = observed_rates[-1] if observed_rates else measured
                else:
                    y = np.array(observed_rates[-3:])
                    x = np.arange(len(y))
                    slope = np.polyfit(x, y, 1)[0]
                    predicted = max(1.0, y[-1] + slope)
                required = int(math.ceil(predicted * smean / rho))
                required = max(MIN_INST, min(MAX_INST, required))
                if t - last_scale >= tau:
                    desired = required
            if desired != n_inst:
                if desired > n_inst:
                    for i in range(n_inst, desired):
                        ready_at[i] = t + start
                else:
                    for i in range(desired, n_inst):
                        work[i] = 0.0
                        ready[i] = False
                n_inst = desired
                last_scale = t

        # ---- activate replicas whose startup finished
        for i in range(n_inst):
            if not ready[i] and ready_at[i] >= 0 and t >= ready_at[i]:
                ready[i] = True
                ready_at[i] = -1.0

        # ---- service
        for i in range(n_inst):
            if ready[i]:
                served = min(dt, work[i])
                work[i] -= served
                busy_seconds += served
                ready_seconds += dt
                win_busy += served
                win_ready += dt

        # ---- dispatch arrivals
        ready_idx = [i for i in range(n_inst) if ready[i]]
        if ready_idx:
            for _ in range(arrivals):
                demand = float(rng_svc.lognormal(mean=mu_ln, sigma=sig))
                if lb == "least_connections":
                    target = min(ready_idx, key=lambda i: work[i])
                elif lb == "random":
                    target = int(rng_lb.choice(ready_idx))
                else:
                    target = ready_idx[rr % len(ready_idx)]
                    rr += 1
                rt = work[target] + demand
                resp.append(rt)
                win_resp.append(rt)
                win_total += 1
                if rt > SLA:
                    win_viol += 1
                work[target] += demand

        provisioned_seconds += n_inst * dt

    r = np.array(resp) if resp else np.array([0.0])
    return {
        "mean_rt": float(np.mean(r)),
        "p95_rt": float(np.percentile(r, 95)),
        "sla_violation": float(np.mean(r > SLA)),
        "throughput": float(len(r) / Tsim),
        "avg_util": float(busy_seconds / max(ready_seconds, 1e-9)),
        "avg_instances": float(provisioned_seconds / Tsim),
        "cost": provisioned_seconds / 3600.0 * COST_PER_HOUR,
        "resp": r,
        "series": np.array(series) if record else None,
        "rho_final": float(rho_adapt),
        "rho_trace": rho_trace,
    }


FIELDS = ["mean_rt", "p95_rt", "sla_violation", "throughput",
          "avg_util", "avg_instances", "cost"]


def run_experiments():
    rows = []
    for policy in ["static", "reactive", "hpa", "predictive"]:
        for s in SEEDS:
            rows.append(("E1_scaling", policy, s, simulate(s, policy=policy)))
    for lb in ["round_robin", "least_connections", "random"]:
        for s in SEEDS:
            rows.append(("E2_load_balancing", lb, s,
                         simulate(s, policy="static", lb=lb, burst=2.0, static_n=6)))
    for burst in [1.0, 2.0, 3.0, 4.0]:
        for policy in ["static", "reactive"]:
            for s in SEEDS:
                rows.append(("E3_sensitivity", "%s_burst%g" % (policy, burst), s,
                             simulate(s, policy=policy, burst=burst)))
    for mon in [5.0, 10.0, 20.0]:
        for s in SEEDS:
            rows.append(("E4_monitor", "monitor_%gs" % mon, s,
                         simulate(s, policy="reactive", monitor=mon)))
    for st in [5.0, 15.0, 30.0]:
        for s in SEEDS:
            rows.append(("E5_startup", "startup_%gs" % st, s,
                         simulate(s, policy="reactive", startup=st)))
    for sg in [0.20, 0.35, 0.50]:
        for s in SEEDS:
            rows.append(("E6_variability", "sigma_%.2f" % sg, s,
                         simulate(s, policy="predictive", sigma=sg)))
    for rho in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]:
        for s in SEEDS:
            rows.append(("E7_headroom", "rho_%.2f" % rho, s,
                         simulate(s, policy="predictive", target_util=rho)))
    for fc in ["naive", "trend"]:
        for s in SEEDS:
            rows.append(("E8_forecast", fc, s,
                         simulate(s, policy="predictive", forecast=fc)))
    for burst in [1.0, 2.0, 3.0, 4.0]:
        for rho in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]:
            for s in SEEDS:
                rows.append(("E9_surface", "b%g_r%.2f" % (burst, rho), s,
                             simulate(s, policy="predictive", burst=burst, target_util=rho)))
    for dt in [0.5, 0.25, 0.10]:
        for policy in ["static", "predictive"]:
            for s in SEEDS[:10]:
                rows.append(("E10_step", "%s_dt%.2f" % (policy, dt), s,
                             simulate(s, policy=policy, dt=dt)))
    for n in [4, 6, 8, 10, 12]:
        for s in SEEDS:
            rows.append(("E11_static", "n%d" % n, s,
                         simulate(s, policy="static", static_n=n)))
    # E12: trace-driven evaluation on real Wikimedia traffic shapes
    traces = load_traces()
    for name, trace in traces.items():
        for policy in ["static", "reactive", "hpa", "predictive"]:
            for s in SEEDS:
                rows.append(("E12_trace", "%s_%s" % (name, policy), s,
                             simulate(s, policy=policy, trace=trace)))
    # E14: adaptive headroom against fixed settings
    for cfg, kw in [("adaptive", dict(policy="adaptive")),
                    ("fixed_0.40", dict(policy="predictive", target_util=0.40)),
                    ("fixed_0.50", dict(policy="predictive", target_util=0.50)),
                    ("fixed_0.70", dict(policy="predictive", target_util=0.70))]:
        for s_ in SEEDS:
            rows.append(("E14_adaptive", cfg, s_, simulate(s_, **kw)))
    # E15: the same adaptive rule on the three measured traces
    traces = load_traces()
    for name, tr in traces.items():
        for cfg, kw in [("adaptive", dict(policy="adaptive", trace=tr)),
                        ("fixed_0.70", dict(policy="predictive", trace=tr, target_util=0.70)),
                        ("fixed_0.50", dict(policy="predictive", trace=tr, target_util=0.50))]:
            for s_ in SEEDS:
                rows.append(("E15_trace_adaptive", "%s_%s" % (name, cfg), s_,
                             simulate(s_, **kw)))
    # E13: horizon sensitivity
    for horizon in [600.0, 1200.0]:
        for policy in ["static", "predictive"]:
            for s in SEEDS:
                rows.append(("E13_horizon", "%s_h%g" % (policy, horizon), s,
                             simulate(s, policy=policy, horizon=horizon)))
    return rows


def save_csv(rows):
    path = os.path.join(HERE, "final_report_results.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "configuration", "seed"] + FIELDS)
        for exp, cfg, seed, r in rows:
            w.writerow([exp, cfg, seed] + ["%.6f" % r[f] for f in FIELDS])
    print("Saved", path)


def aggregate(rows):
    out = {}
    for exp, cfg, seed, r in rows:
        out.setdefault((exp, cfg), []).append(r)
    return {k: {f: (float(np.mean([v[f] for v in vals])),
                   float(np.std([v[f] for v in vals], ddof=1)) if len(vals) > 1 else 0.0)
                for f in FIELDS} for k, vals in out.items()}


def save_summary(summary):
    path = os.path.join(HERE, "final_report_summary.txt")
    with open(path, "w", encoding="utf-8") as fh:
        for (exp, cfg), m in summary.items():
            fh.write("%-16s %-22s " % (exp, cfg))
            fh.write(" ".join("%s=%.4f+/-%.4f" % (f, m[f][0], m[f][1]) for f in FIELDS))
            fh.write("\n")
    print("Saved", path)


def save_timeseries():
    path = os.path.join(HERE, "final_report_timeseries.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "time_s", "mean_rt", "utilisation", "instances", "sla_rate", "arrival_rate"])
        for policy in ["static", "reactive", "predictive"]:
            ser = simulate(1, policy=policy, record=True)["series"]
            for row in ser:
                w.writerow([policy] + ["%.4f" % x for x in row])
    print("Saved", path)


if __name__ == "__main__":
    rows = run_experiments()
    save_csv(rows)
    summary = aggregate(rows)
    save_summary(summary)
    save_timeseries()
    print("\nE1 (30 seeds):")
    for p in ["static", "reactive", "predictive"]:
        m = summary[("E1_scaling", p)]
        print("  %-11s RT=%7.3f  P95=%7.3f  SLA=%5.1f%%  util=%.3f  cost=%.4f"
              % (p, m["mean_rt"][0], m["p95_rt"][0], m["sla_violation"][0] * 100,
                 m["avg_util"][0], m["cost"][0]))
    print("\nE11 static sweep:")
    for n in [4, 6, 8, 10, 12]:
        m = summary[("E11_static", "n%d" % n)]
        print("  N=%2d  RT=%7.3f  P95=%7.3f  SLA=%5.1f%%  cost=%.4f"
              % (n, m["mean_rt"][0], m["p95_rt"][0], m["sla_violation"][0] * 100, m["cost"][0]))
    print("\nE3 1x reactive check:")
    m = summary[("E3_sensitivity", "reactive_burst1")]
    print("  RT=%.3f SLA=%.1f%%" % (m["mean_rt"][0], m["sla_violation"][0] * 100))
