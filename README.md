# Sigmawave F1: tracker fix and speed-up

Candidate: Wahyu Fahrizal Al Fayyadh
Time spent on this module: 3 hours

The original task description is in `TASK_README.md`. `make_scene()`, `detect()` and the evaluation loop in `run()` are unchanged; only the tracker was rewritten.

## Run

```bash
pip install -r requirements.txt          # numpy, scipy
python tracker_task.py                   # default load (60 objects, 900 frames)
python tracker_task.py --objects 80 --frames 1200

python baseline/tracker_task_original.py # original tracker, for comparison
python tools/bench.py                    # ID switches + FPS, 3 seeds x 2 loads
python tools/diagnose.py                 # why each ID switch happened
python tests/test_tracker.py             # small checks (also runs under pytest)
```

## Results

Official script output on my laptop (ASUS ROG, Windows, Intel(R) Core(TM) Ultra 9 275HX, Python venv with numpy and scipy from requirements.txt). Before and after were run on the same machine, one after the other.

| Load | ID switches before | ID switches after | FPS before | FPS after | Speed-up |
|---|---|---|---|---|---|
| 60 objects x 900 frames | 2124 | 14 | 323 | 6408 | 19.9x |
| 80 objects x 1200 frames | 3825 | 68 | 182 | 4564 | 25.0x |

ID switch counts do not depend on the machine: the scene and the detector are seeded, so anyone running the script should get exactly 2124 → 14 and 3825 → 68. FPS does depend on the hardware, so on another machine the absolute numbers will differ; the before/after ratio on the same machine is the meaningful number. The FPS columns in the files under `results/` come from earlier development runs and should be read the same way: compare before and after within a file, not against this table.

Across more seeds (`results/`), total ID switches over both loads:

| Seeds | Before | After |
|---|---|---|
| 0, 1, 2 (used for tuning) | 20,289 | 225 |
| 3, 4, 5 (held out) | 18,148 | 189 |

The held-out seeds were not used to pick any parameter, and the improvement holds there, so the result is not just tuned to seed 0.

## How I found the problems

**Speed.** `cProfile` on the original (`results/00_baseline_cprofile.txt`): `iou()` takes about 80% of the run time. It is called once per track-detection pair, about 3,300 times per frame at 60 objects, each call doing Python `max`/`min` on scalars. The cost grows with tracks x detections, which is why the heavier load drops to 99 FPS.

**ID switches.** I wrote `tools/diagnose.py` to classify every switch by what happened just before it (`results/00_baseline_switch_causes.txt`):

| Cause | Share of 2,124 switches |
|---|---|
| Object was not detected in the previous frame | 92% |
| Object took a track that belonged to another object | 4% |
| Object was detected last frame but got a brand-new ID | 4% |

The detector drops each object with probability 0.04, so 60 x 900 x 0.04 ≈ 2,160 misses are expected, which matches the 1,951 "after miss" switches almost one to one. That pointed straight at track deletion.

## What I changed, in commit order

1. **Bug: tracks were deleted after one missed frame.** `update()` rebuilt `self.tracks` from the current frame's detections only, so a track that was not matched in a frame disappeared, and the object received a new ID when it was detected again. Unmatched tracks are now kept for up to `max_age` frames. ID switches 2124 → 304.
2. **Bug: first match instead of best match.** The loop gave each detection the first track in dict order with IoU ≥ 0.3, not the best one. Close neighbours took each other's tracks, which then also produced spurious new IDs. Replaced with a global optimal assignment (`scipy.optimize.linear_sum_assignment` on the IoU matrix), then rejecting pairs under the threshold. 304 → 85.
3. **Constant-velocity prediction.** Objects move up to about 10 px per frame, and after a miss the gap doubles. Each track now keeps a smoothed velocity and its box is moved by it every frame (also while coasting), and IoU is computed against the predicted box. 85 → 38.
4. **Vectorised the tracker.** Track state moved from dicts of tuples to numpy arrays; the IoU matrix is one broadcasting operation (`iou_matrix`), and prediction, update and ageing are array operations. ID switches are identical to step 3 on every seed, so the behaviour did not change. On my laptop, FPS went from 323 to 6,408 at the default load. `tests/` checks `iou_matrix` against the original scalar `iou()`.
5. **Tuned the three parameters** on seeds 0-2 and checked them on held-out seeds 3-5 (`tools/sweep.py`, `results/05_sweep.txt`). Heavier velocity smoothing works best because the scene has constant velocities apart from wall bounces. Final defaults: `iou_thresh=0.1`, `max_age=5`, `vel_alpha=0.1`. 38 → 14.

## What is left, and why

**Remaining ID switches.** 13 of the 14 remaining switches at the default load happen while the object overlaps another ground-truth object with IoU above 0.5, meaning two boxes almost on top of each other. With boxes only and similar sizes there is no signal that separates them. Fixing these needs either a better motion model (a proper Kalman filter with velocity uncertainty, so a crossing pair keeps its own momentum) or an appearance cue, which this mock detector does not provide.

**Remaining time.** After the changes, the tracker itself is no longer the main cost. In the profile, `detect()` (which I am not allowed to change) now takes about two-thirds as long as the whole tracker update. The timed loop in `run()` includes `detect()` and the evaluation, so the reported FPS is now limited by those as much as by the tracker. `tools/bench.py` reports a separate tracker-only FPS, which shows how fast the tracker itself is without the detector and evaluation.

**Parameters are tuned for this synthetic scene.** An IoU gate of 0.1 is only safe here because prediction keeps true matches well above it. On real video with camera motion or bigger jumps I would expect to use a higher gate, or a distance-based gate on the prediction.

## With more time

- Replace the smoothed velocity with a Kalman filter (position, velocity and their uncertainty), and gate matches by Mahalanobis distance instead of a fixed IoU threshold.
- Handle bounces explicitly: if a track's prediction leaves the frame, reflect its velocity, as the scene does.
- Report IDF1 and HOTA alongside raw ID switches. ID switches alone reward a tracker that rarely changes IDs even when they are wrong.
- For much larger object counts, gate candidate pairs with a spatial grid before building the IoU matrix, so cost grows closer to linearly.

## AI usage for this module

I used Claude (Anthropic) to help with profiling commands, the diagnosis script, the vectorised implementation and this write-up. I reviewed the changes, checked that the vectorised version gives identical ID-switch counts to the loop version on every seed, and kept the tuning honest by holding out seeds 3-5. One place where the first suggestion was not right for this scene: the initial velocity smoothing (alpha 0.5) and IoU gate (0.3) were generic defaults; the sweep showed that much heavier smoothing is better here because objects move at constant speed, and that the best value sat at the edge of the first grid, so the grid had to be extended before choosing.

## Repository layout

```
tracker_task.py                 fixed and vectorised tracker (scene, detector, run() unchanged)
baseline/tracker_task_original.py   original kit, untouched, for before numbers
tools/bench.py                  ID switches, loop FPS and tracker-only FPS over seeds and loads
tools/diagnose.py               classifies each ID switch by cause
tools/sweep.py                  parameter sweep with held-out seeds
tests/test_tracker.py           IoU equivalence and the two association bugs
results/                        raw outputs for every step above
TASK_README.md                  original task description
```
