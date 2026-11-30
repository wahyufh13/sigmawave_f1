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


def iou_matrix(a, b):
    """Vectorised IoU between every row of a (N,4) and b (M,4), boxes as
    (cx, cy, w, h). Same formula as iou() above, computed for all pairs."""
    a1 = a[:, None, :2] - a[:, None, 2:] / 2          # (N,1,2) top-left
    a2 = a[:, None, :2] + a[:, None, 2:] / 2          # (N,1,2) bottom-right
    b1 = b[None, :, :2] - b[None, :, 2:] / 2          # (1,M,2)
    b2 = b[None, :, :2] + b[None, :, 2:] / 2
    wh = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = a[:, 2] * a[:, 3]
    area_b = b[:, 2] * b[:, 3]
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


class Tracker:
    """IoU tracker with constant-velocity prediction and global assignment.

    Track state lives in numpy arrays (one row per track) so prediction, the
    IoU matrix and the state update are each a few vectorised operations
    instead of a Python call per track-detection pair.

    Correctness fixes relative to the original kit:
      1. Unmatched tracks are kept alive for max_age frames. The original
         dropped any track not matched in the current frame, so a single
         missed detection always produced an ID switch.
      2. Association is a global optimal assignment (Hungarian on IoU). The
         original gave each detection the first track above the threshold,
         in dict order, so neighbours stole each other's ids.
      3. Matching uses a constant-velocity prediction of each box instead of
         the stale box from the last frame the object was seen.
    """

    def __init__(self, iou_thresh=0.3, max_age=3, vel_alpha=0.5):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.vel_alpha = vel_alpha
        self.next_id = 0
        self.ids = np.empty(0, dtype=np.int64)       # (N,)
        self.boxes = np.empty((0, 4))                # (N,4) cx, cy, w, h
        self.vel = np.empty((0, 2))                  # (N,2) px per frame
        self.missed = np.empty(0, dtype=np.int64)    # (N,) frames since match

    def update(self, dets):
        D = np.asarray(dets, dtype=float).reshape(-1, 4)
        n_det, n_trk = len(D), len(self.ids)

        # 1) predict
        self.boxes[:, :2] += self.vel

        # 2) associate: Hungarian on IoU, then gate by threshold
        det_track = np.full(n_det, -1, dtype=np.int64)   # row index into tracks
        matched = np.zeros(n_trk, dtype=bool)
        if n_trk and n_det:
            m = iou_matrix(self.boxes, D)
            rows, cols = linear_sum_assignment(m, maximize=True)
            keep = m[rows, cols] >= self.iou_thresh
            rows, cols = rows[keep], cols[keep]
            det_track[cols] = rows
            matched[rows] = True

            # 3) update matched tracks: velocity from the innovation, spread
            #    over the number of frames since the last match
            gap = (self.missed[rows] + 1)[:, None]
            self.vel[rows] += self.vel_alpha * (D[cols, :2] - self.boxes[rows, :2]) / gap
            self.boxes[rows] = D[cols]
            self.missed[rows] = 0

        # 4) age unmatched tracks, delete the ones that coasted too long
        self.missed[~matched] += 1
        alive = self.missed <= self.max_age
        remap = np.cumsum(alive) - 1                  # old row -> new row
        self.ids, self.boxes = self.ids[alive], self.boxes[alive]
        self.vel, self.missed = self.vel[alive], self.missed[alive]
        has = det_track >= 0
        det_track[has] = remap[det_track[has]]        # matched rows are alive

        # 5) new tracks for unmatched detections
        new = np.flatnonzero(~has)
        if len(new):
            new_ids = np.arange(self.next_id, self.next_id + len(new))
            self.next_id += len(new)
            start = len(self.ids)
            self.ids = np.concatenate([self.ids, new_ids])
            self.boxes = np.vstack([self.boxes, D[new]])
            self.vel = np.vstack([self.vel, np.zeros((len(new), 2))])
            self.missed = np.concatenate([self.missed, np.zeros(len(new), dtype=np.int64)])
            det_track[new] = np.arange(start, start + len(new))

        return self.ids[det_track].tolist()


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
