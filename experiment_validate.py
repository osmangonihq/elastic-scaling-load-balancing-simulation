# coding=utf-8
"""
Empirical validation of the queueing core.

Two measurements on this host:
  (1) container cold-start time, using podman (validates the startup delay d);
  (2) response-time distribution of a real multi-process queue with k workers,
      compared against the simulator at the same arrival rate and service demand.

Writes validation_results.csv.
"""
import csv
import hashlib
import json
import math
import os
import queue
import random
import statistics as st
import subprocess
import threading
import time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "validation_results.csv")

K = 4                 # servers
TARGET_MEAN = 0.18    # seconds of CPU work per job
SLA = 0.5


def cpu_work(iterations):
    h = b"seed"
    for _ in range(iterations):
        h = hashlib.sha256(h).digest()
    return h


def calibrate_iterations(samples=40):
    """Find the iteration count that yields TARGET_MEAN seconds of CPU work."""
    lo, hi = 1000, 4000000
    for _ in range(22):
        mid = (lo + hi) // 2
        t0 = time.perf_counter()
        cpu_work(mid)
        dt = time.perf_counter() - t0
        if dt < TARGET_MEAN:
            lo = mid
        else:
            hi = mid
    return (lo + hi) // 2


def worker(in_q, out_q, iterations):
    while True:
        item = in_q.get()
        if item is None:
            break
        jid, iters, submit_t = item
        cpu_work(iters)
        out_q.put((jid, submit_t, time.perf_counter()))


def run_load(lam, duration, iterations, sigma):
    rng = random.Random(12345)
    in_q = mp.Queue()
    out_q = mp.Queue()
    procs = [mp.Process(target=worker, args=(in_q, out_q, iterations)) for _ in range(K)]
    for p in procs:
        p.start()

    results = []
    submitted = {}
    jid = 0
    t_end = time.perf_counter() + duration
    next_arrival = time.perf_counter()

    while time.perf_counter() < t_end:
        now = time.perf_counter()
        if now >= next_arrival:
            iters = int(iterations * math.exp(rng.gauss(0.0, sigma) - 0.5 * sigma * sigma))
            iters = max(200, iters)
            submitted[jid] = now
            in_q.put((jid, iters, now))
            jid += 1
            next_arrival += rng.expovariate(lam)
        while True:
            try:
                j, t0, t1 = out_q.get_nowait()
                results.append(t1 - t0)
            except queue.Empty:
                break
        time.sleep(0.0005)

    for _ in range(K):
        in_q.put(None)
    for p in procs:
        p.join(timeout=5)

    return results


def measure_service(iterations, n=300):
    """Sequential service times with no contention."""
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        cpu_work(iterations)
        out.append(time.perf_counter() - t0)
    return out


def container_startup():
    """Cold-start time of a small container (podman), if available."""
    times = []
    try:
        subprocess.run(["podman", "pull", "-q", "docker.io/library/alpine:3.20"],
                       check=True, capture_output=True, timeout=180)
    except Exception:
        return []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run(["podman", "run", "--rm", "docker.io/library/alpine:3.20",
                        "true"], check=True, capture_output=True, timeout=60)
        times.append(time.perf_counter() - t0)
    return times


def main():
    print("calibrating CPU work ...")
    iters = calibrate_iterations()
    print("iterations per job:", iters)

    print("measuring service times (no contention) ...")
    svc = measure_service(iters)
    mu = st.mean(svc)
    sd = st.pstdev(svc)
    sigma = math.sqrt(math.log(1 + (sd / mu) ** 2))
    print("service mean %.4f s, sd %.4f s, sigma %.3f" % (mu, sd, sigma))

    print("measuring container cold start ...")
    starts = container_startup()
    print("startup samples:", ["%.2f" % s for s in starts])

    rows = []
    for lam in [8.0, 10.0, 12.0, 14.0, 16.0, 18.0]:
        print("load test lambda=%.1f ..." % lam)
        resp = run_load(lam, 30.0, iters, sigma)
        if len(resp) < 20:
            continue
        resp = resp[int(0.2 * len(resp)):]          # discard warm-up
        resp_sorted = sorted(resp)
        rows.append({
            "kind": "queue",
            "lambda": lam,
            "workers": K,
            "measured_mean": st.mean(resp),
            "measured_p95": resp_sorted[int(0.95 * (len(resp_sorted) - 1))],
            "measured_sla": sum(1 for r in resp if r > SLA) / len(resp),
            "measured_n": len(resp),
            "service_mean": mu,
            "service_sigma": sigma,
        })
        print("   n=%d mean=%.3f p95=%.3f sla=%.1f%%"
              % (len(resp), rows[-1]["measured_mean"], rows[-1]["measured_p95"],
                 rows[-1]["measured_sla"] * 100))

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(HERE, "validation_meta.json"), "w") as fh:
        json.dump({"iterations": iters, "service_mean": mu, "service_sigma": sigma,
                   "container_startup": starts}, fh, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
