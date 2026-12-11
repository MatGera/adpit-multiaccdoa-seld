# train.py -- Train the SELD network, or export it for the edge.
#
#   python3 train.py --data STARSS23 --out model.pt     train
#   python3 train.py --untrained model.pt               random weights, to
#                                                       try edge.py without
#                                                       a trained model
#   python3 train.py --export model.pt model.onnx       ONNX for TensorRT
#
# The data directory must follow the DCASE layout:
#
#   STARSS23/foa_dev/<subset>/fold3_room4_mix001.wav     4 channel FOA, 24 kHz
#   STARSS23/metadata_dev/<subset>/fold3_room4_mix001.csv
#
# The fold number in the file name decides what a recording is used for
# (--train-folds and --val-folds; by default the STARSS23 split: fold 3 to
# train, fold 4 to validate). Synthetic mixtures in the same layout can be
# added by putting them in the same directories with their own folds.
#
# How it works:
#
#  1. Features (features.py) are computed once per recording and cached as
#     .npy files in --cache, then memory mapped: the dataset doesn't need
#     to fit in RAM and the second run starts immediately. The cache knows
#     nothing about how features are computed: if you change features.py,
#     delete the cache directory.
#  2. The mean and standard deviation of every feature channel and mel band
#     are measured on the training set and stored inside the model.
#  3. Training takes random 5 second chunks, rotated and mirrored (ACS, see
#     below) and masked in time and frequency, and minimizes the ADPIT loss.
#  4. After each epoch the model is run on the validation recordings and
#     scored with the SELD metrics of accdoa.py. The model with the best
#     SELD error is written to --out.
#
# See LICENSE for copyright and license information.

import argparse
import math
import os
import random
import re
import time

import numpy as np
import torch

import accdoa
import model as seld
import util
from features import (CHANNELS, FRAMES_PER_LABEL, MEL_BANDS, SAMPLE_RATE,
                      features, read_wav)
from util import log, LL_NOTICE

# The 13 classes of STARSS23, in the order of their indexes in the
# metadata files. Use --classes to train on something else.
STARSS23_CLASSES = [
    'female_speech', 'male_speech', 'clapping', 'telephone', 'laughter',
    'domestic_sounds', 'walk_footsteps', 'door_open_close', 'music',
    'musical_instrument', 'water_tap', 'bell', 'knock']

# -----------------------------------------------------------------------------
# Reading the dataset
# -----------------------------------------------------------------------------

# Read a DCASE metadata file: one line per active event per 100 ms frame,
# "frame,class,source,azimuth,elevation" plus an optional distance that
# we don't use. Returns a list of (frame, class, source, azimuth,
# elevation) tuples, the input of accdoa.make_labels().
def read_events(path):
    events = []
    with open(path) as f:
        for line in f:
            fields = line.strip().split(',')
            try:
                events.append((int(fields[0]), int(fields[1]),
                               int(fields[2]), float(fields[3]),
                               float(fields[4])))
            except (ValueError, IndexError):
                continue        # Header or empty line.
    return events

# Find every recording under 'root' that has both audio and metadata.
# Returns a list of dicts with the paths, the name and the fold.
def find_recordings(root):
    recordings = []
    audio_root = os.path.join(root, 'foa_dev')
    for directory, _, files in sorted(os.walk(audio_root)):
        for name in sorted(files):
            if not name.endswith('.wav'):
                continue
            wav = os.path.join(directory, name)
            relative = os.path.relpath(wav, audio_root)
            csv = os.path.join(root, 'metadata_dev', relative[:-4] + '.csv')
            fold = re.match(r'fold(\d+)', name)
            if fold and os.path.exists(csv):
                recordings.append({'name': relative[:-4], 'wav': wav,
                                   'csv': csv, 'fold': int(fold.group(1))})
    return recordings

# Make sure the features of a recording are in the cache, computing them
# the first time, and return (path of the cached features, labels). The
# features are not returned: they are memory mapped by whoever needs them
# with np.load(path, mmap_mode='r'). Passing paths around, and not arrays,
# is what keeps the DataLoader workers from receiving a private copy of
# the whole dataset on systems that don't fork.
#
# DCASE ships FOA in ACN channel order, W Y Z X. Everything here uses
# W X Y Z, so the channels are reordered here, once.
def load_recording(rec, cache, classes):
    path = os.path.join(cache, rec['name'].replace(os.sep, '__') + '.npy')
    if not os.path.exists(path):
        audio, rate = read_wav(rec['wav'])
        if rate != SAMPLE_RATE or audio.shape[0] != 4:
            raise ValueError('%s: expected 4 channels at %d Hz, got %d at %d'
                             % (rec['wav'], SAMPLE_RATE, audio.shape[0], rate))
        x = features(audio[[0, 3, 1, 2]])
        x = x[:, :x.shape[1] // FRAMES_PER_LABEL * FRAMES_PER_LABEL]
        os.makedirs(cache, exist_ok=True)
        np.save(path + '.tmp.npy', x)
        os.replace(path + '.tmp.npy', path)
    frames = np.load(path, mmap_mode='r').shape[1] // FRAMES_PER_LABEL
    return path, accdoa.make_labels(read_events(rec['csv']), frames, classes)

# Mean and standard deviation of every (channel, mel band) over all the
# training frames, accumulated in float64 one recording at a time.
def feature_stats(data):
    total = np.zeros((CHANNELS, MEL_BANDS))
    squares = np.zeros((CHANNELS, MEL_BANDS))
    count = 0
    for path, _ in data:
        x = np.load(path).astype(np.float64)
        total += x.sum(axis=1)
        squares += (x ** 2).sum(axis=1)
        count += x.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 1e-8))
    return mean[:, None, :].astype(np.float32), std[:, None, :].astype(np.float32)

# -----------------------------------------------------------------------------
# Augmentation
# -----------------------------------------------------------------------------

# Audio channel swapping (ACS, Mazzon et al. 2019). Rotating the sound
# field by multiples of 90 degrees around the vertical axis, and mirroring
# it left/right or up/down, only swaps and negates the X, Y, Z channels.
# So we get 16 versions of every recording, all physically plausible, with
# labels that are known exactly: the label vectors go through the same
# 3x3 matrix M.
#
# Since M only swaps and negates, it can be applied to the features
# directly, no need to go back to the audio: the log-mel maps of X, Y, Z
# are swapped (energy doesn't care about the sign) and the intensity maps,
# which are linear in X, Y, Z, are multiplied by M.
def acs_matrices():
    matrices = []
    for k in range(4):
        c, s = round(math.cos(k * math.pi / 2)), round(math.sin(k * math.pi / 2))
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
        for mirror_y in (1, -1):
            for mirror_z in (1, -1):
                matrices.append(rotation @ np.diag([1, mirror_y, mirror_z]))
    return [m.astype(np.float32) for m in matrices]

ACS = acs_matrices()

def apply_acs(x, labels, M):
    source = np.abs(M).argmax(axis=1)       # Row i takes input channel source[i].
    sign = M[np.arange(3), source]
    x = x.copy()
    x[1:4] = x[1 + source]
    x[4:7] = sign[:, None, None] * x[4 + source]
    labels = labels.copy()
    labels[..., 1:] = labels[..., 1:] @ M.T
    return x, labels

# Training chunks: SEQUENCE label frames (5 seconds) cut from random places,
# with ACS and one time and one frequency mask. Masked areas are set to the
# feature mean, which the network's normalization turns into zero.
SEQUENCE = 50

class Chunks(torch.utils.data.Dataset):
    def __init__(self, data, mean, augment=True):
        self.data, self.mean, self.augment = data, mean, augment
        # One entry per half chunk of audio, so an epoch sees every
        # recording about twice, at random offsets.
        self.index = [i for i, (_, labels) in enumerate(data)
                      for _ in range(max(1, 2 * len(labels) // SEQUENCE))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        path, labels = self.data[self.index[i]]
        x = np.load(path, mmap_mode='r')
        start = random.randint(0, max(0, len(labels) - SEQUENCE))
        labels = labels[start:start + SEQUENCE]
        x = np.array(x[:, start * FRAMES_PER_LABEL:
                          (start + SEQUENCE) * FRAMES_PER_LABEL])
        if len(labels) < SEQUENCE:              # Recording shorter than a chunk.
            pad = SEQUENCE - len(labels)
            labels = np.pad(labels, ((0, pad), (0, 0), (0, 0), (0, 0)))
            x = np.concatenate(
                [x, np.broadcast_to(self.mean, (CHANNELS, pad * FRAMES_PER_LABEL,
                                                MEL_BANDS))], axis=1)
        if self.augment:
            x, labels = apply_acs(x, labels, random.choice(ACS))
            t = random.randint(0, 25)
            t0 = random.randint(0, x.shape[1] - t)
            x[:, t0:t0 + t] = self.mean
            f = random.randint(0, 8)
            f0 = random.randint(0, MEL_BANDS - f)
            x[:, :, f0:f0 + f] = self.mean[:, :, f0:f0 + f]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(labels)

# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

# Run the model on whole recordings, a chunk at a time, and score the
# decoded events against the labels.
@torch.no_grad()
def evaluate(net, data, device, threshold=0.5):
    net.eval()
    predicted, reference = [], []
    step = SEQUENCE * FRAMES_PER_LABEL
    for path, labels in data:
        x = np.load(path, mmap_mode='r')
        for start in range(0, x.shape[1], step):
            chunk = torch.from_numpy(np.array(x[:, start:start + step]))
            out = net(chunk[None].to(device))[0].float().cpu().numpy()
            for frame in out:
                predicted.append([(c, v) for c, _, v in
                                  accdoa.decode(frame, threshold)])
        reference += [accdoa.label_events(frame) for frame in labels]
    return accdoa.seld_metrics(predicted, reference[:len(predicted)])

# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def read_classes(path):
    if not path:
        return STARSS23_CLASSES
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]

def network(args, classes):
    return seld.SeldNet(classes, d_model=args.d_model, layers=args.layers,
                        heads=args.heads, kernel=args.kernel,
                        dropout=args.dropout)

def train(args):
    classes = read_classes(args.classes)
    device = pick_device(args.device)
    recordings = find_recordings(args.data)
    train_folds = [int(f) for f in args.train_folds.split(',')]
    val_folds = [int(f) for f in args.val_folds.split(',')]
    train_recs = [r for r in recordings if r['fold'] in train_folds]
    val_recs = [r for r in recordings if r['fold'] in val_folds]
    if not train_recs:
        raise SystemExit('No training recordings found in %s' % args.data)
    log(LL_NOTICE, '%d training and %d validation recordings, %d classes, '
        'device %s', len(train_recs), len(val_recs), len(classes), device)

    t0 = time.time()
    train_data = [load_recording(r, args.cache, len(classes)) for r in train_recs]
    val_data = [load_recording(r, args.cache, len(classes)) for r in val_recs]
    log(LL_NOTICE, 'Features ready in %.1f seconds', time.time() - t0)

    net = network(args, classes)
    mean, std = feature_stats(train_data)
    net.mean.copy_(torch.from_numpy(mean))
    net.std.copy_(torch.from_numpy(std))
    net.to(device)
    log(LL_NOTICE, 'Model has %.1fM parameters',
        sum(p.numel() for p in net.parameters()) / 1e6)

    loader = torch.utils.data.DataLoader(
        Chunks(train_data, mean), batch_size=args.batch, shuffle=True,
        num_workers=args.workers, drop_last=True,
        persistent_workers=args.workers > 0)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                          args.epochs)
    # Mixed precision only on CUDA, where it is fast and well supported.
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler(enabled=amp)

    best, best_epoch = None, 0
    for epoch in range(1, args.epochs + 1):
        net.train()
        t0, losses = time.time(), []
        for x, labels in loader:
            x, labels = x.to(device), labels.to(device)
            with torch.autocast(device.type, enabled=amp):
                out = net(x)
            loss = seld.adpit_loss(out.float(), labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        schedule.step()

        m = evaluate(net, val_data, device) if val_data else None
        log(LL_NOTICE, 'epoch %d loss %.4f%s (%.0fs)', epoch,
            np.mean(losses),
            ' | ER %.2f F1 %.2f LE %.1f LR %.2f SELD %.3f' %
            (m['er'], m['f1'], m['le'], m['lr'], m['seld_error']) if m else '',
            time.time() - t0)

        # Without validation data every epoch is "the best": the last
        # model is the one saved.
        score = m['seld_error'] if m else -epoch
        if best is None or score < best:
            best, best_epoch = score, epoch
            seld.save(net, args.out, epoch=epoch, metrics=m)
            log(LL_NOTICE, 'Saved %s', args.out)
        elif epoch - best_epoch >= args.patience:
            log(LL_NOTICE, 'No improvement for %d epochs, stopping',
                args.patience)
            break

# -----------------------------------------------------------------------------
# Untrained models and export
# -----------------------------------------------------------------------------

# Write a model with random weights: its outputs mean nothing, but it has
# the right shapes and speed, which is what is needed to test edge.py,
# server.py and the TensorRT build without spending a day training.
def untrained(args):
    net = network(args, read_classes(args.classes))
    seld.save(net, args.untrained, epoch=0, metrics=None)
    log(LL_NOTICE, 'Saved untrained model %s', args.untrained)

# Export to ONNX for TensorRT, for one fixed window length: the one edge.py
# will use (--window, in seconds, the same option and default of edge.py).
# TensorRT builds an engine for one input shape anyway, and a fixed shape
# avoids a real problem: the TorchScript exporter bakes the sequence length
# into the attention layers, so a "dynamic" time axis would export fine and
# then fail at the first different length.
#
# Why the old TorchScript exporter and not the new one: JetPack 6.0 comes
# with TensorRT 8.6, whose ONNX parser stops at opset 17, and the new
# exporter can't produce anything older than opset 18. The old one prints
# a deprecation warning that we silence, since we know.
#
# The class names go in a text file next to the ONNX file, where edge.py
# looks for them when it is given a TensorRT engine.
def export(args):
    import warnings

    source, target = args.export
    net = seld.load(source)
    frames = round(args.window * 10) * FRAMES_PER_LABEL
    x = torch.zeros(1, CHANNELS, frames, MEL_BANDS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        torch.onnx.export(net, (x,), target, input_names=['features'],
                          output_names=['accdoa'], opset_version=17,
                          dynamo=False)
    classes = os.path.splitext(target)[0] + '.classes'
    with open(classes, 'w') as f:
        f.write('\n'.join(net.config['classes']) + '\n')
    log(LL_NOTICE, 'Exported %s and %s', target, classes)

def main():
    p = argparse.ArgumentParser(description='Train the SELD network.')
    p.add_argument('--data', help='dataset directory (DCASE layout)')
    p.add_argument('--out', default='model.pt', help='best model is saved here')
    p.add_argument('--untrained', metavar='PATH',
                   help='just write a model with random weights')
    p.add_argument('--export', nargs=2, metavar=('MODEL', 'ONNX'),
                   help='export a model to ONNX')
    p.add_argument('--window', type=float, default=0.5,
                   help='seconds of audio per inference, for --export: '
                   'must match edge.py --window')
    p.add_argument('--cache', default='features-cache')
    p.add_argument('--classes', help='file with one class name per line '
                   '(default: the 13 STARSS23 classes)')
    p.add_argument('--train-folds', default='3')
    p.add_argument('--val-folds', default='4')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='auto', help='cuda, mps, cpu or auto')
    p.add_argument('--d-model', type=int, default=512)
    p.add_argument('--layers', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--kernel', type=int, default=51)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()

    util.role = 'T'
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.export:
        export(args)
    elif args.untrained:
        untrained(args)
    elif args.data:
        train(args)
    else:
        p.error('one of --data, --untrained or --export is required')

if __name__ == '__main__':
    main()
