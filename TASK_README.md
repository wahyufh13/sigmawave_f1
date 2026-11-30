# Sigmawave AI — Senior CV Engineer Assessment
## Section F1 — Practical Module (Optimise / Fix)

Thank you for attempting the practical module. This is the part of the
assessment that tells us the most, so take it seriously but don't overbuild —
we read the reasoning and the commits, not just the final numbers.

### What this is

`tracker_task.py` is a small, self-contained multi-object tracking pipeline.
It runs a **mock detector** over a synthetic scene of many moving objects and a
**greedy IoU tracker** that assigns an identity to each object across frames.
It then reports:

- **ID switches** — how often an object's identity flips over time. Lower is
  better; this measures tracking **correctness**.
- **Throughput (FPS)** — how fast the tracker processes frames. Higher is
  better; this measures **performance**.

The detector is intentionally mocked (no model weights, no GPU) so the kit runs
anywhere with only `numpy`. **You are not asked to build a detector.** The task
is the tracker: its correctness and its speed.

### Setup & run

```bash
pip install -r requirements.txt
python tracker_task.py                      # default load
python tracker_task.py --objects 80 --frames 1200   # heavier load
```

You will see a high ID-switch count and a throughput that is lower than it
should be for a stage this simple. Both are fixable.

### Your task

1. **Profile it.** Show us how you found where the time goes and where the
   identity errors come from — don't guess.
2. **Fix the correctness problem.** There is at least one real bug in how the
   tracker associates detections across frames. Find it, fix it, and bring the
   ID-switch count down.
3. **Make it faster.** Improve the throughput meaningfully without breaking
   correctness.
4. **Write it up.** A short note (half a page is fine) covering: what you
   changed and why, how you found each issue, and your **before/after numbers**
   for both ID switches and FPS.

You may change anything **except** `make_scene(...)` and the `detect(...)`
signature and the evaluation logic — those define the fixed problem and how we
score it. You may add files, use any libraries (scipy, numba, etc.), and
restructure the tracker freely.

### What to submit

- A link to a **Git repository** (public, or private with access shared) with
  your changes as readable commits and a short README to run it.
- Your write-up (in the repo or in your main assessment document).

AI assistants are allowed, under the same disclosure rule as the rest of the
assessment. Tell us roughly how long you spent. Partial is fine — if you run
out of time, tell us what you would have done next.

Questions: josh@sigmawave.ai, karchun@sigmawave.ai, felix@sigmawave.ai
