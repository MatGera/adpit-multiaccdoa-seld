# Tests for accdoa.py: labels, decoding and metrics.

import numpy as np

import accdoa
from accdoa import angle_between, decode, make_labels, seld_metrics, unit_vector

def test_unit_vector_convention():
    assert np.allclose(unit_vector(0, 0), [1, 0, 0])        # Front.
    assert np.allclose(unit_vector(90, 0), [0, 1, 0], atol=1e-7)   # Left.
    assert np.allclose(unit_vector(0, 90), [0, 0, 1], atol=1e-7)   # Up.

def test_labels_use_slots_by_number_of_events():
    events = [(0, 1, 0, 0, 0),                              # One event.
              (1, 1, 0, 0, 0), (1, 1, 1, 90, 0),            # Two.
              (2, 1, 0, 0, 0), (2, 1, 1, 90, 0), (2, 1, 2, 180, 0)]
    labels = make_labels(events, 3, 2)
    assert labels.shape == (3, 2, accdoa.SLOTS, 4)
    assert list(labels[0, 1, :, 0]) == [1, 0, 0, 0, 0, 0]
    assert list(labels[1, 1, :, 0]) == [0, 1, 1, 0, 0, 0]
    assert list(labels[2, 1, :, 0]) == [0, 0, 0, 1, 1, 1]
    assert labels[:, 0].sum() == 0
    assert np.allclose(labels[1, 1, 2, 1:], unit_vector(90, 0))

def test_events_outside_the_recording_are_ignored():
    labels = make_labels([(5, 0, 0, 0, 0), (0, 9, 0, 0, 0)], 3, 2)
    assert labels.sum() == 0

def test_decode_merges_duplicated_tracks():
    frame = np.zeros((2, accdoa.TRACKS, 3), np.float32)
    frame[0, 0] = 0.9 * unit_vector(30, 0)
    frame[0, 1] = 0.8 * unit_vector(35, 0)                  # Same event.
    frame[0, 2] = 0.7 * unit_vector(-90, 0)                 # Another one.
    frame[1, 0] = 0.3 * unit_vector(0, 0)                   # Too weak.
    events = decode(frame, threshold=0.5)
    assert len(events) == 2
    (c1, conf1, v1), (c2, conf2, v2) = events
    assert c1 == c2 == 0
    assert abs(conf1 - 0.9) < 1e-6 and abs(conf2 - 0.7) < 1e-6
    assert angle_between(v1, unit_vector(32.5, 0)) < 0.5
    assert angle_between(v2, unit_vector(-90, 0)) < 1e-3

def test_perfect_predictions_score_zero_error():
    ref = [[(0, unit_vector(10, 0))], [(1, unit_vector(50, 5)),
                                       (1, unit_vector(-50, 5))], []]
    m = seld_metrics(ref, ref)
    assert m['f1'] == 1 and m['er'] == 0 and m['le'] == 0 and m['lr'] == 1
    assert m['seld_error'] == 0

def test_metrics_count_errors():
    ref = [[(0, unit_vector(0, 0))], [(0, unit_vector(0, 0))]]
    pred = [[(0, unit_vector(10, 0))],                      # Good, 10 deg.
            [(0, unit_vector(90, 0))]]                      # Right class, far.
    m = seld_metrics(pred, ref, threshold=20)
    assert abs(m['le'] - 50) < 1e-6                         # (10 + 90) / 2.
    assert m['lr'] == 1                                     # Both matched.
    assert abs(m['f1'] - 0.5) < 1e-6                        # 1 TP, 1 FP, 1 FN.
    missed = seld_metrics([[]], [[(0, unit_vector(0, 0))]])
    assert missed['f1'] == 0 and missed['lr'] == 0 and missed['er'] == 1

def test_matching_pairs_nearest_directions():
    P = [unit_vector(90, 0), unit_vector(0, 0)]
    R = [unit_vector(5, 0), unit_vector(85, 0), unit_vector(180, 0)]
    pairs = dict(accdoa.best_matching(P, R))
    assert pairs == {0: 1, 1: 0}
