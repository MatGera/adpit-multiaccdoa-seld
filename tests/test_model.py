# Tests for model.py (the network and the ADPIT loss) and for the training
# augmentation in train.py. Skipped if torch is not installed.

import os
import tempfile

import numpy as np
import pytest

torch = pytest.importorskip('torch')

import accdoa
import model as seld
import train
from accdoa import make_labels, unit_vector
from features import SAMPLE_RATE, features, plane_wave

def tiny(classes=3):
    return seld.SeldNet(['c%d' % i for i in range(classes)], d_model=32,
                        layers=1, heads=2, kernel=5).eval()

def test_one_output_frame_per_label_frame():
    out = tiny()(torch.zeros(2, 7, 100, 64))
    assert out.shape == (2, 10, 3, accdoa.TRACKS, 3)
    assert out.abs().max() <= 1

def test_save_and_load():
    net = tiny()
    x = torch.randn(1, 7, 50, 64)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'm.pt')
        seld.save(net, path, epoch=3)
        again = seld.load(path)
    assert again.config == net.config
    assert torch.allclose(net(x), again(x))

# Network output that matches 'labels' exactly, with the events laid on the
# tracks according to 'order' (a permutation of the three tracks).
def perfect_output(labels, order):
    frames, classes = labels.shape[:2]
    out = torch.zeros(1, frames, classes, accdoa.TRACKS, 3)
    for f in range(frames):
        for c in range(classes):
            active = [labels[f, c, s, 1:] for s in range(accdoa.SLOTS)
                      if labels[f, c, s, 0]]
            if not active:
                continue
            if len(active) == 1:
                tracks = active * 3                     # A0 A0 A0
            elif len(active) == 2:
                tracks = [active[0], active[1], active[1]]  # B0 B1 B1
            else:
                tracks = active                         # C0 C1 C2
            for t, v in zip(order, tracks):
                out[0, f, c, t] = torch.from_numpy(v)
    return out

def test_adpit_is_zero_and_invariant_to_track_order():
    events = [(0, 0, 0, 30, 0),
              (1, 0, 0, 30, 0), (1, 0, 1, -60, 10),
              (2, 2, 0, 0, 0), (2, 2, 1, 120, 0), (2, 2, 2, -120, 0)]
    labels = make_labels(events, 3, 3)
    target = torch.from_numpy(labels)[None]
    for order in [(0, 1, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)]:
        loss = seld.adpit_loss(perfect_output(labels, order), target)
        assert loss.item() < 1e-10

def test_adpit_penalizes_wrong_answers():
    labels = make_labels([(0, 1, 0, 45, 0)], 1, 2)
    target = torch.from_numpy(labels)[None]
    right = perfect_output(labels, (0, 1, 2))
    silent = torch.zeros_like(right)
    wrong_class = right.flip(2)
    assert seld.adpit_loss(silent, target) > 0
    assert seld.adpit_loss(wrong_class, target) > seld.adpit_loss(silent, target)

def test_adpit_gradient_flows():
    labels = make_labels([(0, 0, 0, 45, 0)], 2, 2)
    pred = torch.zeros(1, 2, 2, 3, 3, requires_grad=True)
    seld.adpit_loss(pred, torch.from_numpy(labels)[None]).backward()
    assert pred.grad.abs().sum() > 0

def test_acs_on_features_equals_rotating_the_audio():
    # Rotating and mirroring the sound field and then computing features
    # must give the same result as computing features and applying ACS to
    # them: this is what allows augmenting the cached features.
    rng = np.random.default_rng(5)
    u = unit_vector(40, 25)
    foa = plane_wave(u, SAMPLE_RATE // 2, rng)
    x = features(foa)
    labels = make_labels([(0, 0, 0, 40, 25)], 5, 1)
    assert len(train.ACS) == 16
    for M in train.ACS:
        rotated = foa.copy()
        rotated[1:] = M @ foa[1:]
        x_acs, labels_acs = train.apply_acs(x, labels, M)
        assert np.allclose(features(rotated), x_acs, atol=1e-3)
        assert np.allclose(labels_acs[0, 0, 0, 1:], M @ u, atol=1e-6)
