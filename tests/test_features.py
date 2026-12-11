# Tests for features.py: shapes, alignment, and that the intensity vectors
# really point to the source.

import numpy as np

import accdoa
from features import (CHANNELS, FRAMES_PER_LABEL, MEL, MEL_BANDS, SAMPLE_RATE,
                      decode_foa, encode_foa, features, plane_wave)

def test_one_second_is_100_frames():
    x = features(np.zeros((4, SAMPLE_RATE), np.float32))
    assert x.shape == (CHANNELS, 100, MEL_BANDS)
    assert x.dtype == np.float32
    assert 100 // FRAMES_PER_LABEL == 10

def test_no_empty_mel_filter():
    assert (MEL.sum(axis=1) > 0).all()

def test_intensity_points_to_the_source():
    rng = np.random.default_rng(1)
    for azimuth, elevation in [(0, 0), (90, 0), (-135, 30), (60, -45)]:
        u = accdoa.unit_vector(azimuth, elevation)
        x = features(plane_wave(u, SAMPLE_RATE, rng))
        iv = x[4:].mean(axis=(1, 2))
        # For a single plane wave the normalized intensity is 0.75 * u.
        assert np.allclose(iv, 0.75 * u, atol=1e-3)

def test_level_does_not_change_intensity():
    rng = np.random.default_rng(2)
    u = accdoa.unit_vector(30, 10)
    loud = features(plane_wave(u, SAMPLE_RATE, rng, level=1.0))
    soft = features(plane_wave(u, SAMPLE_RATE, rng, level=0.001))
    assert np.allclose(loud[4:].mean(axis=(1, 2)), soft[4:].mean(axis=(1, 2)),
                       atol=1e-3)
    assert loud[0].mean() > soft[0].mean() + 50      # 60 dB apart.

def test_tetrahedral_encoding_of_cardioid_capsules():
    # Ideal cardioids pointing at the cube diagonals, in the order of
    # TETRA_TO_FOA: the encoded signal must be SN3D FOA, W = s, X = s*ux...
    axes = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3 ** 0.5
    s = np.random.default_rng(3).standard_normal(1000).astype(np.float32)
    for azimuth, elevation in [(0, 0), (45, 20), (-120, -60)]:
        u = accdoa.unit_vector(azimuth, elevation)
        capsules = np.stack([s * (1 + a @ u) / 2 for a in axes])
        foa = encode_foa(capsules)
        assert np.allclose(foa, np.stack([s, s * u[0], s * u[1], s * u[2]]),
                           atol=1e-5)

def test_a_format_round_trip():
    foa = np.random.default_rng(4).standard_normal((4, 500)).astype(np.float32)
    assert np.allclose(encode_foa(decode_foa(foa)), foa, atol=1e-5)
