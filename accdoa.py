# accdoa.py -- The Multi-ACCDOA representation: how sound events become
# training targets, how network outputs become sound events again, and how
# to score them.
#
# ACCDOA ("activity coupled Cartesian direction of arrival") describes an
# event with a single 3D vector: the direction says where the sound comes
# from, the length says how sure we are that it is there at all. A vector
# of length zero is silence. One vector per class can't describe two
# people talking at the same time, so Multi-ACCDOA has TRACKS vectors per
# class:
#
#   network output for one 100 ms frame: (classes, TRACKS, 3)
#
# Nothing tells the network which track a given event should use, and
# the loss in model.py (ADPIT) is built to not care. The price is that
# the network often reports the same event on more than one track, so
# decode() must merge tracks of the same class pointing the same way.
#
# This file is numpy only: the edge device can decode without torch.
#
# See LICENSE for copyright and license information.

import itertools

import numpy as np

TRACKS = 3      # Up to three overlapping events of the same class.
SLOTS = 6       # Label slots per class, see make_labels().

# -----------------------------------------------------------------------------
# Directions
# -----------------------------------------------------------------------------

# Unit vector for a direction given in degrees (DCASE convention: x front,
# y left, z up, azimuth counterclockwise).
def unit_vector(azimuth, elevation):
    az, el = np.radians(azimuth), np.radians(elevation)
    return np.array([np.cos(el) * np.cos(az),
                     np.cos(el) * np.sin(az),
                     np.sin(el)], dtype=np.float32)

# Angle in degrees between two vectors, which need not be unit length.
# atan2(|u x v|, u . v) rather than the arccos of the cosine: arccos is
# badly conditioned near 0 and 180 degrees, where two identical float32
# vectors would come out a few thousandths of a degree apart.
def angle_between(u, v):
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)),
                                       np.dot(u, v))))

# -----------------------------------------------------------------------------
# Labels
# -----------------------------------------------------------------------------

# Build the ADPIT targets for a recording: an array (frames, classes,
# SLOTS, 4) where each slot is [activity, x, y, z].
#
# 'events' is a list of (frame, class, source, azimuth, elevation) tuples,
# one per active event per 100 ms frame, like the rows of the STARSS23
# metadata files.
#
# For every class, in every frame, the events of that class are counted
# and stored in a different group of slots according to how many they are:
#
#   1 event:   slot 0              (A0)
#   2 events:  slots 1, 2          (B0, B1)
#   3 events:  slots 3, 4, 5       (C0, C1, C2)
#
# This looks strange but it is what makes the loss cheap: knowing the
# number of overlapping events, the loss only has to try the 13 ways to
# lay them on the three output tracks (1 for A, 6 for B, 6 for C) instead
# of every possible assignment. Events are sorted by source number so the
# same source tends to stay in the same slot. A fourth event of the same
# class in the same frame is dropped: this is very rare in real recordings.
def make_labels(events, frames, classes):
    labels = np.zeros((frames, classes, SLOTS, 4), dtype=np.float32)
    groups = {}
    for frame, cls, source, azimuth, elevation in events:
        if 0 <= frame < frames and 0 <= cls < classes:
            groups.setdefault((frame, cls), []).append(
                (source, azimuth, elevation))
    for (frame, cls), group in groups.items():
        group.sort()
        slots = {1: [0], 2: [1, 2]}.get(len(group), [3, 4, 5])
        for slot, (source, azimuth, elevation) in zip(slots, group):
            labels[frame, cls, slot, 0] = 1
            labels[frame, cls, slot, 1:] = unit_vector(azimuth, elevation)
    return labels

# The reference events of one label frame (classes, SLOTS, 4), as a list
# of (class, unit vector).
def label_events(frame):
    return [(c, frame[c, s, 1:])
            for c in range(frame.shape[0])
            for s in range(SLOTS) if frame[c, s, 0] > 0.5]

# -----------------------------------------------------------------------------
# Decoding
# -----------------------------------------------------------------------------

# Turn one output frame (classes, TRACKS, 3) into a list of events
# (class, confidence, unit vector).
#
# A track is active if its vector is longer than 'threshold'. Active
# tracks of the same class closer than 'merge_angle' degrees are the same
# event reported twice (see the top of the file), so they are merged: the
# direction is the mean of the group, the confidence is the longest
# vector of the group. Tracks are visited from the longest to the shortest,
# so every group is seeded by its most confident track.
def decode(frame, threshold=0.5, merge_angle=15.0):
    events = []
    for c in range(frame.shape[0]):
        tracks = [v for v in frame[c] if np.linalg.norm(v) > threshold]
        tracks.sort(key=lambda v: -np.linalg.norm(v))
        groups = []
        for v in tracks:
            for group in groups:
                if angle_between(group[0], v) < merge_angle:
                    group.append(v)
                    break
            else:
                groups.append([v])
        for group in groups:
            mean = np.mean(group, axis=0)
            confidence = max(float(np.linalg.norm(v)) for v in group)
            events.append((c, min(confidence, 1.0),
                           mean / np.linalg.norm(mean)))
    return events

# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

# Pair the predicted directions P with the reference directions R (both
# lists of vectors) so that the sum of the angles is minimal. There are
# at most three events per class, so trying every assignment is both the
# simplest and the fastest way. Returns a list of (index in P, index in R).
def best_matching(P, R):
    if not P or not R:
        return []
    swap = len(P) > len(R)
    small, large = (R, P) if swap else (P, R)
    best, best_cost = None, None
    for perm in itertools.permutations(range(len(large)), len(small)):
        cost = sum(angle_between(small[i], large[j])
                   for i, j in enumerate(perm))
        if best_cost is None or cost < best_cost:
            best, best_cost = perm, cost
    pairs = list(enumerate(best))
    return [(j, i) for i, j in pairs] if swap else pairs

# Score predictions against references with the four classic SELD metrics.
# 'predicted' and 'reference' are lists (one entry per frame) of lists of
# (class, vector) events.
#
#   F1   location aware F-score: a prediction is a true positive if it has
#        the right class and is within 'threshold' degrees from a reference
#        event, otherwise it is a false positive (and the reference it was
#        matched to, a false negative).
#   ER   error rate: (substitutions + deletions + insertions) / references.
#   LE   localization error: mean angle between matched pairs of the same
#        class, whatever the distance.
#   LR   localization recall: fraction of reference events that got paired
#        with a prediction of the same class.
#
#   SELD error = (ER + (1 - F1) + LE/180 + (1 - LR)) / 4, lower is better.
#
# Warning: this is computed on 100 ms frames with counts summed over all
# the classes. The DCASE challenge uses one second segments and averages
# over classes, so these numbers are good to compare models with each
# other, not with published results. Use the official DCASE evaluation
# code for that.
def seld_metrics(predicted, reference, threshold=20.0):
    tp = fp = fn = 0
    substitutions = deletions = insertions = 0
    angles = 0.0
    localized = references = 0
    for pred, ref in zip(predicted, reference):
        frame_fp = frame_fn = 0
        for c in {k for k, _ in pred} | {k for k, _ in ref}:
            P = [v for k, v in pred if k == c]
            R = [v for k, v in ref if k == c]
            references += len(R)
            pairs = best_matching(P, R)
            for i, j in pairs:
                angle = angle_between(P[i], R[j])
                angles += angle
                localized += 1
                if angle <= threshold:
                    tp += 1
                else:
                    frame_fp += 1
                    frame_fn += 1
            frame_fp += len(P) - len(pairs)
            frame_fn += len(R) - len(pairs)
        fp += frame_fp
        fn += frame_fn
        substitutions += min(frame_fp, frame_fn)
        deletions += max(0, frame_fn - frame_fp)
        insertions += max(0, frame_fp - frame_fn)

    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    er = (substitutions + deletions + insertions) / max(1, references)
    le = angles / localized if localized else 180.0
    lr = localized / max(1, references)
    return {'er': er, 'f1': f1, 'le': le, 'lr': lr,
            'seld_error': (er + (1 - f1) + le / 180 + (1 - lr)) / 4}
