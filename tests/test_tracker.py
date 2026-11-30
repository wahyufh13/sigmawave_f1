"""Quick checks: run with  python -I -m pytest -q tests  (or python -I tests/test_tracker.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tracker_task as tt


def test_iou_matrix_matches_scalar_iou():
    rng = np.random.default_rng(0)
    a = np.column_stack([rng.uniform(0, 200, (50, 2)), rng.uniform(5, 60, (50, 2))])
    b = np.column_stack([rng.uniform(0, 200, (40, 2)), rng.uniform(5, 60, (40, 2))])
    m = tt.iou_matrix(a, b)
    ref = np.array([[tt.iou(x, y) for y in b] for x in a])
    assert np.allclose(m, ref)


def test_id_survives_single_missed_frame():
    tr = tt.Tracker()
    first = tr.update([(100.0, 100.0, 50.0, 50.0)])
    tr.update([])                                   # missed frame
    again = tr.update([(110.0, 100.0, 50.0, 50.0)])
    assert first == again


def test_best_match_wins_over_first_match():
    # Two tracks; the detection overlaps both above the threshold, but the
    # second track is the far better match. First-match would pick track 0.
    tr = tt.Tracker()
    ids = tr.update([(100.0, 100.0, 60.0, 60.0), (130.0, 100.0, 60.0, 60.0)])
    out = tr.update([(129.0, 100.0, 60.0, 60.0)])
    assert out == [ids[1]]


def test_empty_frames():
    tr = tt.Tracker()
    assert tr.update([]) == []
    assert tr.update([(1.0, 1.0, 2.0, 2.0)]) == [0]
    assert tr.update([]) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
