"""
Sigmawave AI - Senior CV Engineer Assessment
Section F1 (Practical: Optimise / Fix)

A small, self-contained multi-object tracking pipeline.

It runs a (mock) detector over a synthetic multi-object scene and a greedy
IoU tracker that assigns identities across frames, then reports two things:

    1. ID switches  - how often an object's identity flips over time
                      (lower is better; this reflects tracking CORRECTNESS)
    2. Throughput   - frames per second (higher is better; PERFORMANCE)

The detector is intentionally mocked (no model weights, no GPU) so the kit
runs anywhere with only numpy. Your job is NOT to build a detector - it is to
make this tracker correct and fast. See README.md.

Run:
    python tracker_task.py
    python tracker_task.py --objects 80 --frames 1200   # heavier load
"""
import argparse
import time
import numpy as np
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------
# Scene generation (ground truth). Do not change - this is the fixed problem.
# --------------------------------------------------------------------------
def make_scene(num_objects, num_frames, width=1920, height=1080, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform([0, 0], [width, height], size=(num_objects, 2))
    vel = rng.uniform(-7, 7, size=(num_objects, 2))
    size = rng.uniform(40, 90, size=(num_objects, 2))
    frames = []
    for _ in range(num_frames):
        pos += vel
        for d, limit in ((0, width), (1, height)):
            out = (pos[:, d] < 0) | (pos[:, d] > limit)
            vel[out, d] *= -1
        pos[:, 0] = np.clip(pos[:, 0], 0, width)
        pos[:, 1] = np.clip(pos[:, 1], 0, height)
        frames.append([(i, (pos[i, 0], pos[i, 1], size[i, 0], size[i, 1]))
                       for i in range(num_objects)])
    return frames


# --------------------------------------------------------------------------
# Mock detector. Emits boxes WITHOUT identities (as a real detector would),
# with position jitter and occasional single-frame misses (occlusion).
# Keeps a hidden ground-truth id per detection, used ONLY for evaluation.
# --------------------------------------------------------------------------
def detect(frame_objs, rng, drop_prob=0.04, jitter=3.0):
    dets, gt_ids = [], []
    for gid, (x, y, w, h) in frame_objs:
        if rng.random() < drop_prob:
            continue  # brief miss / occlusion this frame
        dets.append((x + rng.normal(0, jitter), y + rng.normal(0, jitter), w, h))
        gt_ids.append(gid)
    return dets, gt_ids


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax1, ay1, ax2, ay2 = ax - aw / 2, ay - ah / 2, ax + aw / 2, ay + ah / 2
    bx1, by1, bx2, by2 = bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    """IoU tracker with constant-velocity prediction and global assignment.

    Each track keeps its last matched box and a smoothed velocity. Every
    frame the box is moved by the velocity before computing IoU, so a fast
    object (up to ~10 px/frame here) still overlaps its own prediction, and
    a track that coasts through a missed frame keeps moving with its object.
    """

    def __init__(self, iou_thresh=0.3, max_age=3, vel_alpha=0.5):
        self.tracks = {}       # track_id -> predicted box for this frame
        self.vel = {}          # track_id -> smoothed (vx, vy) per frame
        self.missed = {}       # track_id -> consecutive frames without a match
        self.next_id = 0
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.vel_alpha = vel_alpha

    def update(self, dets):
        out_ids = [None] * len(dets)
        track_ids = list(self.tracks.keys())

        # Predict: move every track by its velocity before matching.
        for tid in track_ids:
            x, y, w, h = self.tracks[tid]
            vx, vy = self.vel[tid]
            self.tracks[tid] = (x + vx, y + vy, w, h)

        cost = []
        for tid in track_ids:
            tbox = self.tracks[tid]
            row = []
            for d in dets:
                row.append(iou(tbox, d))
            cost.append(row)

        # BUG FIX 2: the original loop gave each detection the FIRST track
        # (in dict order) whose IoU passed the threshold, not the best one.
        # When two objects are close, a detection can take its neighbour's
        # track, and the neighbour then gets a new id or a stolen one.
        # Solve the assignment globally (Hungarian, maximise total IoU) and
        # reject pairs below the threshold afterwards.
        used_tracks = set()
        if track_ids and dets:
            iou_m = np.asarray(cost)
            rows, cols = linear_sum_assignment(-iou_m)
            for ti, di in zip(rows, cols):
                if iou_m[ti, di] >= self.iou_thresh:
                    out_ids[di] = track_ids[ti]
                    used_tracks.add(track_ids[ti])

        # BUG FIX 1: the original rebuilt self.tracks from this frame's
        # detections only, so a track whose object was missed for a single
        # frame was deleted and the object got a brand-new id on its next
        # detection. Keep unmatched tracks alive for up to max_age frames.
        for tid in track_ids:
            if tid not in used_tracks:
                self.missed[tid] += 1
                if self.missed[tid] > self.max_age:
                    del self.tracks[tid], self.vel[tid], self.missed[tid]

        a = self.vel_alpha
        for di, d in enumerate(dets):
            tid = out_ids[di]
            if tid is None:
                tid = out_ids[di] = self.next_id
                self.next_id += 1
                self.vel[tid] = (0.0, 0.0)
            else:
                # Update velocity from the jump between prediction and match.
                # The prediction already includes the old velocity, so the
                # innovation spread over the gap corrects it.
                gap = self.missed[tid] + 1
                px, py = self.tracks[tid][:2]
                vx, vy = self.vel[tid]
                vx += a * (d[0] - px) / gap
                vy += a * (d[1] - py) / gap
                self.vel[tid] = (vx, vy)
            self.tracks[tid] = d
            self.missed[tid] = 0
        return out_ids


def run(num_objects, num_frames, seed):
    frames = make_scene(num_objects, num_frames, seed=seed)
    rng = np.random.default_rng(seed + 123)
    tracker = Tracker()
    last_track_for_gt = {}
    id_switches = 0

    t0 = time.perf_counter()
    for frame_objs in frames:
        dets, gt_ids = detect(frame_objs, rng)
        out_ids = tracker.update(dets)
        for gid, tid in zip(gt_ids, out_ids):
            if gid in last_track_for_gt and last_track_for_gt[gid] != tid:
                id_switches += 1
            last_track_for_gt[gid] = tid
    dt = time.perf_counter() - t0

    fps = num_frames / dt if dt > 0 else float("inf")
    print(f"frames={num_frames}  objects={num_objects}")
    print(f"ID switches : {id_switches}")
    print(f"time        : {dt:.2f} s")
    print(f"throughput  : {fps:.1f} FPS")
    return id_switches, fps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", type=int, default=60)
    ap.add_argument("--frames", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args.objects, args.frames, args.seed)
