# coding=utf-8
"""
Containerised validation: four HTTP containers behind a round-robin client.

Measures (a) cold-start time from `podman run -d` to the first successful
response, and (b) end-to-end response latency under Poisson arrivals at several
load levels. Writes container_results.csv and container_meta.json.
"""
import csv
import json
import math
import os
import random
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "docker.io/library/python:3.11-alpine"
SERVICE = 0.18
SIGMA = 0.35
K = 4
BASE_PORT = 18010
SLA = 0.5

SERVER = os.path.join(HERE, "container_server.py")

SERVER_SRC = '''import http.server, socketserver, time, random, math
SERVICE = {svc}
SIGMA = {sig}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        d = random.lognormvariate(math.log(SERVICE) - 0.5 * SIGMA ** 2, SIGMA)
        time.sleep(d)
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")
    def log_message(self, *a):
        pass
socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("0.0.0.0", 8000), H) as s:
    s.serve_forever()
'''


def write_server():
    with open(SERVER, "w", encoding="utf-8") as fh:
        fh.write(SERVER_SRC.format(svc=SERVICE, sig=SIGMA))


def start_containers():
    starts = []
    for i in range(K):
        name = "val%d" % i
        subprocess.run(["podman", "rm", "-f", name], capture_output=True)
        port = BASE_PORT + i
        t0 = time.perf_counter()
        subprocess.run(["podman", "run", "-d", "--name", name,
                        "-p", "%d:8000" % port,
                        "-v", "%s:/app/srv.py:ro,z" % SERVER,
                        IMAGE, "python", "/app/srv.py"],
                       check=True, capture_output=True)
        ready = None
        for _ in range(200):
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=1) as r:
                    if r.status == 200:
                        ready = time.perf_counter() - t0
                        break
            except Exception:
                time.sleep(0.05)
        starts.append(ready)
    return starts


def stop_containers():
    for i in range(K):
        subprocess.run(["podman", "rm", "-f", "val%d" % i], capture_output=True)


def load_test(lam, duration=30.0):
    """Poisson arrivals, each request issued on its own thread (concurrent clients)."""
    rng = random.Random(777)
    ports = [BASE_PORT + i for i in range(K)]
    resp = []
    lock = __import__("threading").Lock()
    rr = [0]

    def one(port):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=15) as r:
                r.read()
            dt = time.perf_counter() - t0
            with lock:
                resp.append(dt)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=128) as pool:
        t_end = time.perf_counter() + duration
        next_arrival = time.perf_counter()
        while time.perf_counter() < t_end:
            now = time.perf_counter()
            if now >= next_arrival:
                port = ports[rr[0] % K]
                rr[0] += 1
                pool.submit(one, port)
                next_arrival += rng.expovariate(lam)
            time.sleep(0.0005)
    return resp


def main():
    write_server()
    print("starting containers ...")
    starts = start_containers()
    print("cold start (s):", ["%.2f" % s if s else "fail" for s in starts])
    rows = []
    try:
        for lam in [4.0, 8.0, 12.0, 16.0]:
            print("load lambda=%.1f ..." % lam)
            r = load_test(lam)
            if len(r) < 20:
                continue
            r = r[int(0.2 * len(r)):]
            r.sort()
            rows.append({
                "lambda": lam,
                "workers": K,
                "measured_mean": sum(r) / len(r),
                "measured_p95": r[int(0.95 * (len(r) - 1))],
                "measured_sla": sum(1 for x in r if x > SLA) / len(r),
                "measured_n": len(r),
                "service_mean": SERVICE,
                "service_sigma": SIGMA,
            })
            print("   n=%d mean=%.3f p95=%.3f sla=%.1f%%"
                  % (len(r), rows[-1]["measured_mean"], rows[-1]["measured_p95"],
                     rows[-1]["measured_sla"] * 100))
    finally:
        stop_containers()
        print("containers removed")

    if rows:
        with open(os.path.join(HERE, "container_results.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(HERE, "container_meta.json"), "w") as fh:
            json.dump({"image": IMAGE, "k": K, "startup_s": starts,
                       "service_mean": SERVICE, "service_sigma": SIGMA}, fh, indent=2)
        print("saved container_results.csv")


if __name__ == "__main__":
    main()
