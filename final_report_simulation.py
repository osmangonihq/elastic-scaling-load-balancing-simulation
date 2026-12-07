# coding=utf-8
"""
Final Report - Extended experimental study of elastic scaling and load balancing.
Reproducible discrete-event simulation with six experiment groups and 21 figures.

Generates:
  final_report_results.csv      raw results for every run
  final_report_summary.txt      aggregated mean +/- std
  figures/fig1 ... fig21        all report figures
  final_report_timeseries.csv   per-window time series for the representative runs
"""

import csv
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
os.makedirs(FIGDIR, exist_ok=True)

# ------------------------------------------------------------ parameters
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
RNG_SEEDS = [11, 22, 33, 44, 55]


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
             static_n=STATIC_N, monitor=None, startup=None, sigma=None, record=False):
    rng = np.random.default_rng(seed)
    mon = monitor or MONITOR
    start = startup or STARTUP
    sig = sigma or SERVICE_SIGMA
    steps = int(T / DT)
    n_inst = static_n if policy == "static" else 3
    work = np.zeros(MAX_INST)
    active_until = np.full(MAX_INST, -1.0)
    ready = np.zeros(MAX_INST, dtype=bool)
    ready[:n_inst] = True
    rr = 0
    last_scale = -COOLDOWN
    rate_history = []
    resp_times = []
    arrivals = 0
    util_samples = []
    inst_samples = []
    cost_seconds = 0.0
    series = []          # (time, mean_rt, util, instances, sla_rate, rate)
    window_resp = []

    for k in range(steps):
        t = k * DT
        rate = workload_rate(t) * (burst / BURST)
        arrivals_this_step = rng.poisson(rate * DT)

        # -- controller decision at monitoring instants -------------------
        if k % int(mon / DT) == 0 and policy != "static" and t > 0:
            avg_util = float(np.mean([min(1.0, work[i]) for i in range(MAX_INST) if ready[i]])) if n_inst else 0.0
            rate_history.append(rate)
            desired = n_inst
            if policy == "reactive":
                if avg_util > UTIL_HIGH and n_inst < MAX_INST and t - last_scale >= COOLDOWN:
                    desired = n_inst + 1
                elif avg_util < UTIL_LOW and n_inst > MIN_INST and t - last_scale >= COOLDOWN:
                    desired = n_inst - 1
            elif policy == "predictive":
                if len(rate_history) >= 3:
                    xs = np.arange(len(rate_history[-3:]))
                    ys = np.array(rate_history[-3:])
                    slope = np.polyfit(xs, ys, 1)[0]
                    predicted = max(1.0, ys[-1] + slope)
                else:
                    predicted = rate
                required = math.ceil(predicted * SERVICE_MEAN / UTIL_HIGH)
                required = max(MIN_INST, min(MAX_INST, required))
                if t - last_scale >= COOLDOWN:
                    desired = required
            if desired > n_inst:
                for i in range(n_inst, desired):
                    active_until[i] = t + start
                n_inst = desired
                last_scale = t
            elif desired < n_inst:
                for i in range(desired, n_inst):
                    work[i] = 0.0
                    ready[i] = False
                n_inst = desired
                last_scale = t

        # -- activate instances whose startup finished --------------------
        for i in range(n_inst):
            if not ready[i] and active_until[i] >= 0 and t >= active_until[i]:
                ready[i] = True
                active_until[i] = -1.0

        # -- process queued work ------------------------------------------
        for i in range(n_inst):
            if ready[i]:
                work[i] = max(0.0, work[i] - DT)

        # -- assign arrivals ----------------------------------------------
        ready_idx = [i for i in range(n_inst) if ready[i]]
        if ready_idx:
            for _ in range(arrivals_this_step):
                demand = float(rng.lognormal(mean=math.log(SERVICE_MEAN), sigma=sig))
                if lb == "least_connections":
                    target = min(ready_idx, key=lambda i: work[i])
                elif lb == "random":
                    target = int(rng.choice(ready_idx))
                else:
                    target = ready_idx[rr % len(ready_idx)]
                    rr += 1
                rt = work[target] + demand
                resp_times.append(rt)
                window_resp.append(rt)
                work[target] += demand
                arrivals += 1

        util = float(np.mean([min(1.0, work[i]) for i in range(n_inst) if ready[i]])) if n_inst else 0.0
        util_samples.append(util)
        inst_samples.append(float(n_inst))
        cost_seconds += sum(1 for i in range(n_inst) if ready[i]) * DT

        # -- record a 10-second window of the time series -----------------
        if record and k % int(mon / DT) == 0 and k > 0:
            w = np.array(window_resp) if window_resp else np.array([0.0])
            series.append((t, float(np.mean(w)), util, float(n_inst),
                           float(np.mean(w > SLA)), rate))
            window_resp = []

    resp = np.array(resp_times) if resp_times else np.array([0.0])
    out = {
        "mean_rt": float(np.mean(resp)),
        "p95_rt": float(np.percentile(resp, 95)),
        "sla_violation": float(np.mean(resp > SLA)),
        "throughput": float(arrivals / T),
        "avg_util": float(np.mean(util_samples)),
        "avg_instances": float(np.mean(inst_samples)),
        "cost": cost_seconds / 3600.0 * COST_PER_HOUR,
        "sorted_resp": np.sort(resp),
    }
    if record:
        out["series"] = np.array(series)
    return out


FIELDS = ["mean_rt", "p95_rt", "sla_violation", "throughput", "avg_util", "avg_instances", "cost"]


def run_experiments():
    rows = []
    for policy in ["static", "reactive", "predictive"]:
        for seed in RNG_SEEDS:
            rows.append(("E1_scaling", policy, seed,
                         simulate(seed, policy=policy, lb="least_connections")))
    for lb in ["round_robin", "least_connections", "random"]:
        for seed in RNG_SEEDS:
            rows.append(("E2_load_balancing", lb, seed,
                         simulate(seed, policy="static", lb=lb, burst=2.0, static_n=6)))
    for burst in [1.0, 2.0, 3.0, 4.0]:
        for policy in ["static", "reactive"]:
            for seed in RNG_SEEDS:
                rows.append(("E3_sensitivity", "%s_burst%g" % (policy, burst), seed,
                             simulate(seed, policy=policy, lb="least_connections", burst=burst)))
    # NEW E4: monitoring-interval sensitivity (reactive policy)
    for mon in [5.0, 10.0, 20.0]:
        for seed in RNG_SEEDS:
            rows.append(("E4_monitor", "monitor_%gs" % mon, seed,
                         simulate(seed, policy="reactive", lb="least_connections", monitor=mon)))
    # NEW E5: startup-delay sensitivity (reactive policy)
    for start in [5.0, 15.0, 30.0]:
        for seed in RNG_SEEDS:
            rows.append(("E5_startup", "startup_%gs" % start, seed,
                         simulate(seed, policy="reactive", lb="least_connections", startup=start)))
    # NEW E6: service-demand variability (predictive policy)
    for sig in [0.20, 0.35, 0.50]:
        for seed in RNG_SEEDS:
            rows.append(("E6_variability", "sigma_%.2f" % sig, seed,
                         simulate(seed, policy="predictive", lb="least_connections", sigma=sig)))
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
    return {key: {f: (np.mean([v[f] for v in vals]), np.std([v[f] for v in vals]))
                  for f in FIELDS} for key, vals in out.items()}


def save_summary(summary):
    path = os.path.join(HERE, "final_report_summary.txt")
    with open(path, "w", encoding="utf-8") as fh:
        for (exp, cfg), m in summary.items():
            fh.write("%-18s %-22s " % (exp, cfg))
            fh.write(" ".join("%s=%.4f+/-%.4f" % (f, m[f][0], m[f][1]) for f in FIELDS))
            fh.write("\n")
    print("Saved", path)


def save_timeseries():
    path = os.path.join(HERE, "final_report_timeseries.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "time_s", "mean_rt", "utilisation", "instances", "sla_rate", "arrival_rate"])
        for policy in ["static", "reactive", "predictive"]:
            s = simulate(11, policy=policy, lb="least_connections", record=True)["series"]
            for row in s:
                w.writerow([policy] + ["%.4f" % x for x in row])
    print("Saved", path)


# ------------------------------------------------------------ figures 1-11
def style():
    plt.rcParams.update({"font.family": "serif", "font.size": 10,
                         "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    boxes = [(0.3,1.4,1.8,1.2,"Clients /\nWorkload generator"),
             (2.9,1.4,1.8,1.2,"Load Balancer\n(RR / LC / Random)"),
             (5.5,2.4,1.9,1.1,"Web tier\n(instance 1..N)"),
             (5.5,0.6,1.9,1.1,"Web tier\n(instance N)"),
             (8.2,1.4,1.6,1.2,"Elastic\nController")]
    for x,y,w,h,label in boxes:
        ax.add_patch(plt.Rectangle((x,y),w,h,fill=True,color="#dce6f1",ec="#1f4e79",lw=1.4))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=9)
    for x1,x2,y in [(2.1,2.9,2.0),(4.7,5.5,2.0),(4.7,5.5,2.0),(7.4,8.2,2.0)]:
        ax.annotate("",xy=(x2,y),xytext=(x1,y),arrowprops=dict(arrowstyle="->",lw=1.5))
    ax.annotate("",xy=(6.45,2.4),xytext=(6.45,1.7),arrowprops=dict(arrowstyle="->",lw=1.2))
    ax.text(9.0,3.4,"monitor CPU / SLA",ha="center",fontsize=8,color="#1f4e79")
    ax.set_title("Simulated cloud-native service architecture",fontsize=11,weight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,"fig1_architecture.png"),bbox_inches="tight"); plt.close(fig)


def fig_workload():
    ts = np.arange(0,T,5); rates=[workload_rate(t) for t in ts]
    fig,ax=plt.subplots(figsize=(7.0,3.2))
    ax.plot(ts,rates,color="#1f4e79",lw=2)
    ax.axvspan(120,420,color="#f2b632",alpha=0.18,label="Burst window")
    ax.set_xlabel("Simulation time (s)"); ax.set_ylabel("Arrival rate (requests/s)")
    ax.set_title("Bursty workload trace"); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,"fig2_workload.png")); plt.close(fig)


def bar_compare(summary,keys,field,ylabel,title,filename,fmt="%.3f",ylim=None):
    vals=[summary[k][field][0] for k in keys]; errs=[summary[k][field][1] for k in keys]
    labels=[k[1].replace("_"," ").title() for k in keys]
    fig,ax=plt.subplots(figsize=(7.0,3.6))
    bars=ax.bar(labels,vals,yerr=errs,capsize=5,
                color=["#4f81bd","#f2b632","#81b1a3","#c0504d"][:len(keys)],edgecolor="black",lw=0.6)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+max(errs)*0.15+0.001,fmt%v,ha="center",fontsize=9)
    ax.set_ylabel(ylabel); ax.set_title(title)
    if ylim: ax.set_ylim(*ylim)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,filename)); plt.close(fig)


def fig_latency_cdf(rows):
    fig,ax=plt.subplots(figsize=(7.0,3.6))
    colors={"static":"#c0504d","reactive":"#4f81bd","predictive":"#81b1a3"}
    for policy in ["static","reactive","predictive"]:
        sample=[r for e,c,s,r in rows if e=="E1_scaling" and c==policy][2]["sorted_resp"]
        ax.plot(sample,np.arange(1,len(sample)+1)/len(sample),label=policy.title(),color=colors[policy],lw=1.8)
    ax.axvline(SLA,color="black",ls="--",lw=1,label="SLA = 0.5 s")
    ax.set_xlim(0,2.0); ax.set_xlabel("Response time (s)"); ax.set_ylabel("Cumulative probability")
    ax.set_title("Response-time distribution (representative run)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,"fig4_cdf.png")); plt.close(fig)


def fig_sensitivity(summary):
    bursts=[1.0,2.0,3.0,4.0]
    fig,axes=plt.subplots(1,2,figsize=(9.0,3.4))
    for ax,field,ylabel in [(axes[0],"sla_violation","SLA violation rate"),
                            (axes[1],"cost","Cost (USD / 10 min)")]:
        for policy,color in [("static","#c0504d"),("reactive","#4f81bd")]:
            ys=[summary[("E3_sensitivity","%s_burst%g"%(policy,b))][field][0] for b in bursts]
            ax.plot(bursts,ys,marker="o",color=color,lw=2,label=policy.title())
        ax.set_xlabel("Burst intensity (x baseline)"); ax.set_ylabel(ylabel)
        ax.legend(); ax.set_title(ylabel)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,"fig7_sensitivity.png")); plt.close(fig)


# ------------------------------------------------------------ NEW figures 12-21
def fig_timeseries(field, ylabel, filename, title):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    colors = {"static":"#c0504d","reactive":"#4f81bd","predictive":"#81b1a3"}
    for policy in ["static","reactive","predictive"]:
        s = simulate(11, policy=policy, lb="least_connections", record=True)["series"]
        ax.plot(s[:,0], s[:,field], lw=1.8, color=colors[policy], label=policy.title())
    ax.axvspan(120, 420, color="#f2b632", alpha=0.14)
    if field == 1: ax.set_ylim(0, 6)
    ax.set_xlabel("Simulation time (s)"); ax.set_ylabel(ylabel)
    ax.set_title(title); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, filename)); plt.close(fig)


def fig_boxplot(rows):
    data=[]
    for policy in ["static","reactive","predictive"]:
        r=[x for e,c,s,x in rows if e=="E1_scaling" and c==policy][2]["sorted_resp"]
        data.append(r[:1500])
    fig,ax=plt.subplots(figsize=(7.0,3.6))
    ax.boxplot(data,labels=["Static","Reactive","Predictive"],showfliers=False,patch_artist=True,
               boxprops=dict(facecolor="#dce6f1"))
    ax.axhline(SLA,color="black",ls="--",lw=1,label="SLA")
    ax.set_ylabel("Response time (s)"); ax.set_title("Distribution of response times (first 1500 requests)")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,"fig16_box.png")); plt.close(fig)


def fig_pareto(summary):
    fig,ax=plt.subplots(figsize=(7.0,3.8))
    cfg=[("static","#c0504d"),("reactive","#4f81bd"),("predictive","#81b1a3")]
    for name,color in cfg:
        m=summary[("E1_scaling",name)]
        ax.scatter(m["cost"][0],m["sla_violation"][0],s=180,color=color,edgecolor="black",zorder=3,label=name.title())
        ax.annotate(name.title(),(m["cost"][0],m["sla_violation"][0]),textcoords="offset points",
                    xytext=(9,6),fontsize=9)
    ax.set_xlabel("Cost (USD per 10 minutes)"); ax.set_ylabel("SLA violation rate")
    ax.set_title("Cost–SLA trade-off of scaling policies"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,"fig17_pareto.png")); plt.close(fig)


def param_sweep(summary, exp, prefix, field, ylabel, title, filename):
    keys=[c for (e,c) in summary if e==exp]
    vals=[summary[(exp,k)][field][0] for k in sorted(keys)]
    labels=[k.replace(prefix,"").replace("_"," ") for k in sorted(keys)]
    fig,ax=plt.subplots(figsize=(6.6,3.4))
    ax.plot(labels,vals,marker="o",color="#1f4e79",lw=2)
    ax.set_xlabel("Parameter"); ax.set_ylabel(ylabel); ax.set_title(title)
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR,filename)); plt.close(fig)


def make_figures(rows, summary):
    style()
    fig_architecture(); fig_workload()
    k1=[("E1_scaling",p) for p in ["static","reactive","predictive"]]
    bar_compare(summary,k1,"mean_rt","Mean response time (s)","Mean response time by scaling policy","fig3_mean_rt.png","%.3f")
    fig_latency_cdf(rows)
    bar_compare(summary,k1,"sla_violation","SLA violation rate","SLA violations by scaling policy","fig5_sla.png","%.3f")
    k2=[("E2_load_balancing",lb) for lb in ["round_robin","least_connections","random"]]
    bar_compare(summary,k2,"p95_rt","P95 response time (s)","Load-balancer comparison (P95 latency)","fig6_lb.png","%.3f")
    fig_sensitivity(summary)
    # new time series
    fig_timeseries(1,"Mean response time per 10 s window (s)","fig12_rt_timeseries.png","Response time over time")
    fig_timeseries(2,"Mean CPU utilisation","fig13_util_timeseries.png","CPU utilisation over time")
    fig_timeseries(3,"Active instances","fig14_instances_timeseries.png","Replica count over time")
    fig_timeseries(4,"SLA violation rate per window","fig15_sla_timeseries.png","SLA violations over time")
    fig_boxplot(rows)
    fig_pareto(summary)
    param_sweep(summary,"E4_monitor","monitor_","mean_rt","Mean response time (s)",
                "Effect of monitoring interval on reactive scaling","fig18_monitor.png")
    param_sweep(summary,"E5_startup","startup_","mean_rt","Mean response time (s)",
                "Effect of startup delay on reactive scaling","fig19_startup.png")
    param_sweep(summary,"E6_variability","sigma_","p95_rt","P95 response time (s)",
                "Effect of service-time variability on predictive scaling","fig20_variability.png")
    # throughput comparison
    bar_compare(summary,k1,"throughput","Offered load (requests/s)","Offered load by experiment","fig21_throughput.png","%.2f")
    print("Figures saved in",FIGDIR)


if __name__ == "__main__":
    rows=run_experiments(); save_csv(rows)
    summary=aggregate(rows); save_summary(summary)
    save_timeseries(); make_figures(rows,summary)
    print("\n=== E1 ===")
    for p in ["static","reactive","predictive"]:
        m=summary[("E1_scaling",p)]
        print("%-11s RT=%.3f P95=%.3f SLA=%.3f inst=%.2f cost=%.4f" %
              (p,m["mean_rt"][0],m["p95_rt"][0],m["sla_violation"][0],m["avg_instances"][0],m["cost"][0]))
