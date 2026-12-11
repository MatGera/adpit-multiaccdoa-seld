# model.py -- The SELD network and the ADPIT loss.
#
# The network reads the features of features.py and writes Multi-ACCDOA
# vectors (see accdoa.py), one output frame every 100 ms:
#
#   (batch, 7, T, 64)                    T feature frames, 10 ms apart
#        |  SE-ResNet: 4 stages x 2 residual blocks,
#        |  pooling 10x in time, 64x in frequency
#   (batch, 512, T/10, 1)
#        |  linear projection
#   (batch, T/10, d_model)
#        |  Conformer encoder: attention for long range context,
#        |  convolution for local patterns
#   (batch, T/10, d_model)
#        |  linear + tanh
#   (batch, T/10, classes, 3 tracks, 3 xyz)
#
# The time pooling is exactly FRAMES_PER_LABEL, so output frame i covers
# feature frames 10i..10i+9, which is label frame i: no trimming, no
# guessing which output goes with which label.
#
# The input normalization (mean and standard deviation of every feature
# channel and mel band, measured on the training set) is part of the
# network, stored with the weights. This way the model file is all the
# edge device needs, and the ONNX export carries it too.
#
# See LICENSE for copyright and license information.

import torch
import torch.nn as nn
import torch.nn.functional as F

from accdoa import TRACKS
from features import CHANNELS, MEL_BANDS, FRAMES_PER_LABEL

# -----------------------------------------------------------------------------
# Convolutional front end
# -----------------------------------------------------------------------------

# Squeeze and excitation: let the block rescale its channels using a
# summary of the whole input. Cheap, and it helps the network decide
# which feature maps matter for the sound at hand.
class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 4))
        self.fc2 = nn.Linear(max(channels // reduction, 4), channels)

    def forward(self, x):
        scale = x.mean(dim=(2, 3))
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(scale))))
        return x * scale[:, :, None, None]

# Two 3x3 convolutions with a shortcut, ResNet style.
class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SqueezeExcitation(cout)
        self.shortcut = nn.Identity()
        if cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                                          nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        return F.relu(y + self.shortcut(x))

# Stages of the front end: (output channels, time pooling, freq pooling).
# The time pooling must multiply to FRAMES_PER_LABEL and the frequency
# pooling to MEL_BANDS, which the asserts below check.
STAGES = [(64, 5, 4), (128, 2, 4), (256, 1, 2), (512, 1, 2)]

# -----------------------------------------------------------------------------
# Conformer
# -----------------------------------------------------------------------------

# One Conformer block (Gulati et al. 2020): half a feed forward layer,
# self attention, a convolution module, the other half feed forward, all
# with residual connections, then a final normalization.
class ConformerBlock(nn.Module):
    def __init__(self, d_model, heads, kernel, dropout):
        super().__init__()
        self.ff1 = self.feed_forward(d_model, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout,
                                          batch_first=True)
        self.conv_norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.depthwise = nn.Conv1d(d_model, d_model, kernel,
                                   padding=kernel // 2, groups=d_model)
        self.conv_bn = nn.BatchNorm1d(d_model)
        self.pointwise2 = nn.Conv1d(d_model, d_model, 1)
        self.ff2 = self.feed_forward(d_model, dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def feed_forward(d_model, dropout):
        return nn.Sequential(nn.LayerNorm(d_model),
                             nn.Linear(d_model, 4 * d_model), nn.SiLU(),
                             nn.Dropout(dropout),
                             nn.Linear(4 * d_model, d_model))

    def forward(self, x):                           # x: (batch, time, d)
        x = x + 0.5 * self.dropout(self.ff1(x))
        y = self.attn_norm(x)
        x = x + self.dropout(self.attn(y, y, y, need_weights=False)[0])
        y = self.conv_norm(x).transpose(1, 2)       # (batch, d, time)
        y = F.glu(self.pointwise1(y), dim=1)
        y = F.silu(self.conv_bn(self.depthwise(y)))
        x = x + self.dropout(self.pointwise2(y).transpose(1, 2))
        x = x + 0.5 * self.dropout(self.ff2(x))
        return self.out_norm(x)

# -----------------------------------------------------------------------------
# The network
# -----------------------------------------------------------------------------

class SeldNet(nn.Module):
    # 'classes' is the list of class names. It is stored in self.config
    # with the other hyperparameters, and save() writes the config in the
    # model file, so a model file is self describing: load() needs nothing
    # else to rebuild the network.
    def __init__(self, classes, d_model=512, layers=8, heads=8, kernel=51,
                 dropout=0.1):
        super().__init__()
        self.config = dict(classes=list(classes), d_model=d_model,
                           layers=layers, heads=heads, kernel=kernel,
                           dropout=dropout)
        self.num_classes = len(classes)
        self.register_buffer('mean', torch.zeros(CHANNELS, 1, MEL_BANDS))
        self.register_buffer('std', torch.ones(CHANNELS, 1, MEL_BANDS))

        blocks, cin, time_pool, freq_pool = [], CHANNELS, 1, 1
        for cout, tp, fp in STAGES:
            blocks += [ResidualBlock(cin, cout), ResidualBlock(cout, cout),
                       nn.AvgPool2d((tp, fp))]
            cin, time_pool, freq_pool = cout, time_pool * tp, freq_pool * fp
        assert time_pool == FRAMES_PER_LABEL and freq_pool == MEL_BANDS
        self.cnn = nn.Sequential(*blocks)

        self.project = nn.Linear(cin, d_model)
        self.conformer = nn.ModuleList(
            [ConformerBlock(d_model, heads, kernel, dropout)
             for _ in range(layers)])
        self.head = nn.Linear(d_model, self.num_classes * TRACKS * 3)

    # (batch, CHANNELS, T, MEL_BANDS) -> (batch, T/10, classes, TRACKS, 3).
    # The final tanh keeps every coordinate in (-1, 1): targets are unit
    # vectors or zero, so there is no reason to let outputs run away.
    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.cnn(x).squeeze(-1).transpose(1, 2)
        x = self.project(x)
        for block in self.conformer:
            x = block(x)
        x = torch.tanh(self.head(x))
        return x.unflatten(-1, (self.num_classes, TRACKS, 3))

# Save a model with its configuration, plus any extra information worth
# keeping (training metrics, epoch, ...).
def save(model, path, **extra):
    torch.save(dict(config=model.config, state=model.state_dict(), **extra),
                path)

# Rebuild a model saved with save(). weights_only=True means loading a
# model file can't run arbitrary code, which matters for files that travel
# over the network to devices.
def load(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = SeldNet(**checkpoint['config'])
    model.load_state_dict(checkpoint['state'])
    return model.to(device).eval()

# -----------------------------------------------------------------------------
# ADPIT loss
# -----------------------------------------------------------------------------

# Auxiliary Duplicating Permutation Invariant Training (Shimada et al.,
# ICASSP 2022), the loss that makes Multi-ACCDOA work.
#
# pred:   (batch, T, classes, TRACKS, 3)   network output
# target: (batch, T, classes, SLOTS, 4)    labels from accdoa.make_labels()
#
# The problem: if two people talk at the same time, which one should go
# on track 0? There is no right answer, so the loss must not depend on
# the order of the tracks. The trick: for each (batch, frame, class) try
# every reasonable way to lay the events on the three tracks, and only
# count the cheapest. With one event (A0) it goes on all three tracks; with
# two events (B0, B1) one of them is duplicated, in 6 possible ways; with
# three (C0, C1, C2) there are 6 permutations. 13 candidates in total:
#
#   A0 A0 A0
#   B0 B0 B1   B0 B1 B0   B0 B1 B1   B1 B0 B0   B1 B0 B1   B1 B1 B0
#   C0 C1 C2   C0 C2 C1   C1 C0 C2   C1 C2 C0   C2 C0 C1   C2 C1 C0
#
# Duplicating events instead of leaving tracks empty is the point: every
# track always has a defined target, so no track is trained to stay silent
# while a sound of its class is present.
#
# Only one of the A, B, C groups is non zero for a given class and frame.
# The candidates of the other two groups would then be all zeros, a target
# that is wrong but sometimes cheap. So each candidate is "padded" with the
# first candidate of the other two groups: an inactive group becomes a
# copy of the active one and can't win by mistake.
#
# Choosing the minimum per (batch, frame, class) element, instead of one
# permutation for the whole batch, is what makes it permutation invariant
# per event, which is the whole idea.
def adpit_loss(pred, target):
    vectors = target[..., :1] * target[..., 1:]     # Zero where inactive.
    A0, B0, B1, C0, C1, C2 = vectors.unbind(dim=3)
    stack = lambda tracks: torch.stack(tracks, dim=3)

    groups = {
        'A': [stack((A0, A0, A0))],
        'B': [stack(t) for t in ((B0, B0, B1), (B0, B1, B0), (B0, B1, B1),
                                 (B1, B0, B0), (B1, B0, B1), (B1, B1, B0))],
        'C': [stack(t) for t in ((C0, C1, C2), (C0, C2, C1), (C1, C0, C2),
                                 (C1, C2, C0), (C2, C0, C1), (C2, C1, C0))],
    }
    pad = {'A': groups['B'][0] + groups['C'][0],
           'B': groups['A'][0] + groups['C'][0],
           'C': groups['A'][0] + groups['B'][0]}

    losses = torch.stack([((pred - (candidate + pad[g])) ** 2).mean(dim=(-1, -2))
                          for g in 'ABC' for candidate in groups[g]])
    return losses.min(dim=0).values.mean()
