"""Benchmark a tracker module on the fixed problem, several seeds and loads.

Reports ID switches (same rule as tracker_task.run) and two timings:
  loop FPS    - the same timed loop as tracker_task.run (detect + update + eval)
  tracker FPS - time spent inside Tracker.update only
Median of --repeats runs for timing; the scene is built outside the timer, as in run().

Usage: python -I tools/bench.py --module tracker_task
       python -I tools/bench.py --module baseline.tracker_task_original
"""
import argparse
import importlib
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tracker_task as base


def one(mod, objects, frames, seed):
    scene = base.make_scene(objects, frames, seed=seed)
    rng = np.random.default_rng(seed + 123)
    tr = mod.Tracker()
    last, sw, t_upd = {}, 0, 0.0
    t0 = time.perf_counter()
    for fo in scene:
        dets, gt = base.detect(fo, rng)
        t1 = time.perf_counter()
        out = tr.update(dets)
        t_upd += time.perf_counter() - t1
        for g, t in zip(gt, out):
            if g in last and last[g] != t:
                sw += 1
            last[g] = t
    dt = time.perf_counter() - t0
    return sw, frames / dt, frames / t_upd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="tracker_task")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    mod = importlib.import_module(a.module)
    print(f"module: {a.module}")
    print(f"{'load':<14}{'seed':>5}{'ID sw':>8}{'loop FPS':>11}{'tracker FPS':>13}")
    for objects, frames in ((60, 900), (80, 1200)):
        for seed in [int(s) for s in a.seeds.split(",")]:
            runs = [one(mod, objects, frames, seed) for _ in range(a.repeats)]
            sw = runs[0][0]
            lf = statistics.median(r[1] for r in runs)
            tf = statistics.median(r[2] for r in runs)
            print(f"{objects}x{frames:<10}{seed:>5}{sw:>8}{lf:>11.1f}{tf:>13.1f}")


if __name__ == "__main__":
    main()
