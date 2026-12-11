# features.py -- The audio front end: microphone signals in, network input
# out.
#
# This file is used both by train.py and by edge.py, and this is the most
# important thing about it: the network must see in the field exactly the
# same numbers it saw during training. There is only one function that
# turns audio into features, and both sides call it.
#
# The pipeline is short:
#
#   4 capsules (A-format)          tetrahedral microphone array, 24 kHz
#          |  encode_foa()
#          v
#   W X Y Z (B-format, FOA)        one omni + three figure-of-eight signals
#          |  stft()
#          v
#   complex spectra                (4, frames, FFT_SIZE/2+1)
#          |  features()
#          v
#   network input                  (7, frames, MEL_BANDS) float32:
#                                  4 log-mel spectrograms (W X Y Z) and
#                                  3 acoustic intensity vector maps
#
# The intensity vectors are what makes localization possible. For a plane
# wave arriving from the unit direction u, the X, Y and Z signals are just
# the W signal multiplied by the components of u, so in every time-frequency
# bin dominated by that source Re(conj(W) * [X,Y,Z]) points to the source.
# The network learns to read these maps, together with the log-mel energy,
# to tell what is sounding and from where.
#
# Time runs on two clocks. Feature frames are HOP samples (10 ms) apart;
# labels and network outputs are 100 ms apart. The network pools exactly
# FRAMES_PER_LABEL feature frames into one output frame, so one second of
# audio is always 100 feature frames and 10 output frames, and outputs and
# labels are aligned by construction.
#
# Coordinates follow the DCASE convention: x points to the front, y to the
# left, z up. Azimuth grows counterclockwise (towards the left), elevation
# grows upwards.
#
# See LICENSE for copyright and license information.

import wave

import numpy as np

SAMPLE_RATE = 24000         # Hz, the rate of the STARSS23 FOA recordings.
FFT_SIZE = 1024             # 42.7 ms analysis window.
HOP = 240                   # 10 ms between feature frames.
MEL_BANDS = 64
FRAMES_PER_LABEL = 10       # Feature frames in one 100 ms label frame.
LABEL_SAMPLES = HOP * FRAMES_PER_LABEL
CHANNELS = 7                # 4 log-mel maps + 3 intensity vector maps.

# -----------------------------------------------------------------------------
# Reading audio files
# -----------------------------------------------------------------------------

# Read a PCM WAV file (16, 24 or 32 bit integers) as (channels, samples)
# float32 in [-1, 1). The wave module of the standard library is enough
# for the DCASE data, so there is no need for another dependency. Used by
# train.py to read the dataset and by edge.py --replay.
def read_wav(path):
    with wave.open(path) as w:
        rate, channels, width = (w.getframerate(), w.getnchannels(),
                                 w.getsampwidth())
        raw = w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(raw, '<i2') / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        x = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(x >= 1 << 23, x - (1 << 24), x) / 8388608.0
    elif width == 4:
        x = np.frombuffer(raw, '<i4') / 2147483648.0
    else:
        raise ValueError('%s: unsupported sample width %d' % (path, width))
    return x.reshape(-1, channels).T.astype(np.float32), rate

# -----------------------------------------------------------------------------
# A-format to B-format
# -----------------------------------------------------------------------------

# Capsule order: front-left-up, front-right-down, back-left-down,
# back-right-up, the classic Soundfield arrangement.
#
# W is the sum of the capsules and X, Y, Z are front minus back, left
# minus right, up minus down. The scale factors make the output SN3D
# normalized, like the training data: with ideal cardioid capsules
# c_i = s * (1 + d_i . u) / 2, where the capsule axes d_i are the cube
# diagonals (+-1,+-1,+-1)/sqrt(3), the plain sum gives 2s and the plain
# difference gives 2s * u_x / sqrt(3). Hence 1/2 for W and sqrt(3)/2 for
# the rest, so that W = s and X = s * u_x, exactly as in the dataset.
#
# This is only the ideal part of the A-to-B conversion. Real arrays also
# need frequency dependent correction filters, that we don't apply: for an
# array a couple of centimeters wide the error stays in the top octaves.
# If your array is different, this matrix is the thing to change.
_W = 0.5
_D = 3 ** 0.5 / 2
TETRA_TO_FOA = np.array([
    [_W,  _W,  _W,  _W],     # W = FLU + FRD + BLD + BRU
    [_D,  _D, -_D, -_D],     # X = front - back
    [_D, -_D,  _D, -_D],     # Y = left - right
    [_D, -_D, -_D,  _D],     # Z = up - down
], dtype=np.float32)

# Convert capsule signals (4, samples) into FOA (4, samples): W, X, Y, Z.
def encode_foa(capsules):
    return TETRA_TO_FOA @ capsules

# The inverse conversion, only used to fake a microphone in tests and in
# edge.py --fake-audio, so that fake audio goes through encode_foa() like
# the real thing.
def decode_foa(foa):
    return np.linalg.inv(TETRA_TO_FOA).astype(np.float32) @ foa

# Plane wave of white noise arriving from 'direction', as FOA (4, samples).
# This is the simplest possible sound field, and the one where we know the
# right answer, so it is what tests and the fake microphone use.
def plane_wave(direction, samples, rng, level=0.1):
    u = np.asarray(direction, dtype=np.float32)
    u = u / np.linalg.norm(u)
    s = rng.standard_normal(samples).astype(np.float32) * level
    return np.stack([s, u[0] * s, u[1] * s, u[2] * s])

# -----------------------------------------------------------------------------
# Spectra and features
# -----------------------------------------------------------------------------

# Triangular mel filters, (MEL_BANDS, FFT_SIZE/2+1). With 64 bands and a
# 1024 points FFT even the narrowest filter at the bottom covers at least
# one FFT bin: with more bands or a shorter FFT some low filters would be
# empty, and their log would be a constant, useless channel.
def mel_filters():
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = hz(np.linspace(0, mel(SAMPLE_RATE / 2), MEL_BANDS + 2))
    freqs = np.linspace(0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    lo, center, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rise = (freqs - lo) / (center - lo)
    fall = (hi - freqs) / (hi - center)
    return np.maximum(0, np.minimum(rise, fall)).astype(np.float32)

MEL = mel_filters()                                 # For energy: a sum.
MEL_AVERAGE = MEL / MEL.sum(axis=1, keepdims=True)  # For intensity: a mean.
WINDOW = np.hanning(FFT_SIZE + 1)[:-1].astype(np.float32)

# Short time Fourier transform of x, (channels, samples), returning
# (channels, frames, FFT_SIZE/2+1) complex64.
#
# Frame i starts at sample i*HOP. The end of the signal is padded with
# FFT_SIZE-HOP zeros, so a signal of N samples gives exactly N // HOP
# frames: one second is 100 frames, not 96 or 101. Long signals are
# transformed a block of frames at a time, so that a five minute training
# file does not need gigabytes of temporary memory.
def stft(x):
    frames = x.shape[1] // HOP
    x = np.pad(x, ((0, 0), (0, FFT_SIZE - HOP)))
    out = np.empty((x.shape[0], frames, FFT_SIZE // 2 + 1), np.complex64)
    for start in range(0, frames, 1000):
        stop = min(start + 1000, frames)
        idx = np.arange(FFT_SIZE) + HOP * np.arange(start, stop)[:, None]
        out[:, start:stop] = np.fft.rfft(x[:, idx] * WINDOW, axis=-1)
    return out

# Turn FOA audio (4, samples) into the network input (7, frames, MEL_BANDS).
#
# Channels 0-3 are the log-mel energies of W, X, Y, Z, in dB.
#
# Channels 4-6 are the intensity vectors Re(conj(W) * [X,Y,Z]) divided,
# bin by bin, by the energy |W|^2 + (|X|^2+|Y|^2+|Z|^2)/3, and then
# averaged inside each mel band. The division makes the maps independent
# from loudness: for a single plane wave from direction u they are exactly
# 0.75 * u in every bin, whatever the level of the source.
def features(foa):
    spec = stft(foa)
    power = spec.real ** 2 + spec.imag ** 2
    logmel = 10 * np.log10(np.maximum(power @ MEL.T, 1e-10))
    intensity = (np.conj(spec[0]) * spec[1:]).real
    energy = power[0] + power[1:].sum(axis=0) / 3 + 1e-10
    iv = (intensity / energy) @ MEL_AVERAGE.T
    return np.concatenate([logmel, iv]).astype(np.float32)
