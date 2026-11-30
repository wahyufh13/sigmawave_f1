"""Small parameter sweep. Tune on seeds 0-2, then check the chosen setting on
held-out seeds 3-5 so the numbers in the README are not overfitted.
Usage: python -I tools/sweep.py"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tracker_task as tt


def switches(params, objects, frames, seed):
    scene = tt.make_scene(objects, frames, seed=seed)
    rng = np.random.default_rng(seed + 123)
    tr = tt.Tracker(**params)
    last, sw = {}, 0
    for fo in scene:
        dets, gt = tt.detect(fo, rng)
        for g, t in zip(gt, tr.update(dets)):
            if g in last and last[g] != t:
                sw += 1
            last[g] = t
    return sw


def total(params, seeds):
    return sum(switches(params, o, f, s) for o, f in ((60, 900), (80, 1200)) for s in seeds)


grid = dict(iou_thresh=[0.1, 0.2, 0.3], max_age=[2, 3, 5, 8], vel_alpha=[0.3, 0.5, 0.7])
rows = []
for vals in itertools.product(*grid.values()):
    p = dict(zip(grid, vals))
    rows.append((total(p, [0, 1, 2]), p))
rows.sort(key=lambda r: r[0])
default = dict(iou_thresh=0.3, max_age=3, vel_alpha=0.5)
print("tuning seeds 0-2, both loads, total ID switches")
print(f"  current default {default}: {total(default, [0, 1, 2])}")
for sw, p in rows[:8]:
    print(f"  {sw:>5}  {p}")
best = rows[0][1]
print("held-out seeds 3-5:")
print(f"  default: {total(default, [3, 4, 5])}")
print(f"  best   : {total(best, [3, 4, 5])}  {best}")
