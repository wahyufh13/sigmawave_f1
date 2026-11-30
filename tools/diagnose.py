"""Classify every ID switch by cause, using the same scene, detector and
evaluation rule as tracker_task.run(). Diagnostic only: not part of scoring.

Categories (for an object whose track id changed this frame):
  after_miss   - the object was not detected in the previous frame
  new_id       - detected last frame too, but got a freshly created id
  swap         - got an id that belonged to a different object last frame
  other        - anything else

Usage: python -I tools/diagnose.py [--objects 60 --frames 900 --seed 0]
       python -I tools/diagnose.py --module tracker_fast   # diagnose a new tracker
"""
import argparse
import importlib
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tracker_task as base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", type=int, default=60)
    ap.add_argument("--frames", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--module", default="tracker_task")
    a = ap.parse_args()

    mod = importlib.import_module(a.module)
    frames = base.make_scene(a.objects, a.frames, seed=a.seed)
    rng = np.random.default_rng(a.seed + 123)
    tracker = mod.Tracker()
    last_track_for_gt, prev_detected, owner_prev = {}, set(), {}
    causes, switches = Counter(), 0
    for frame_objs in frames:
        dets, gt_ids = base.detect(frame_objs, rng)
        known_before = set(getattr(tracker, "known_ids", lambda: set())()) if hasattr(tracker, "known_ids") else None
        next_before = getattr(tracker, "next_id", None)
        out_ids = tracker.update(dets)
        owner_now = {}
        for gid, tid in zip(gt_ids, out_ids):
            owner_now[tid] = gid
            if gid in last_track_for_gt and last_track_for_gt[gid] != tid:
                switches += 1
                if gid not in prev_detected:
                    causes["after_miss"] += 1
                elif next_before is not None and tid >= next_before:
                    causes["new_id"] += 1
                elif owner_prev.get(tid, gid) != gid:
                    causes["swap"] += 1
                else:
                    causes["other"] += 1
            last_track_for_gt[gid] = tid
        prev_detected, owner_prev = set(gt_ids), owner_now
    print(f"module={a.module} objects={a.objects} frames={a.frames} seed={a.seed}")
    print(f"ID switches: {switches}")
    for k in ("after_miss", "new_id", "swap", "other"):
        print(f"  {k:<11}{causes[k]:>6}  ({100*causes[k]/max(switches,1):.1f}%)")


if __name__ == "__main__":
    main()
