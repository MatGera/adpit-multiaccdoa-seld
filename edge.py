# edge.py -- The program that runs next to the microphones.
#
#   python3 edge.py --model model.pt --id ARRAY_01 --broker cloud:1883
#   python3 edge.py --model seld.engine ...           TensorRT, on a Jetson
#   python3 edge.py --model model.pt --fake-audio 30,10
#   python3 edge.py --model model.pt --replay fold4_room23_mix001.wav
#
# Every 100 ms the agent does this:
#
#   read 100 ms of audio from the array
#     -> append it to a ring buffer holding the last --window seconds
#     -> compute the features of the whole window      (features.py)
#     -> run the network                               (PyTorch or TensorRT)
#     -> decode the last output frame into events      (accdoa.py)
#     -> if something was heard, publish it            (JSON over MQTT)
#
# The message is the same documented in the README, a few hundred bytes:
#
#   {"device_id": "ARRAY_01", "timestamp": "2026-02-21T17:59:28.100Z",
#    "frame_idx": 4201,
#    "predictions": [{"class": "valve_leak", "confidence": 0.94,
#                     "vector": [0.65, 0.70, -0.29]}],
#    "telemetry": {"inference_ms": 12.4, "cpu_temp": 52.0, ...}}
#
# The vector is a unit vector in the frame of the array (x front, y left,
# z up); the server knows the pose of every array and does the rest. The
# timestamp is the end of the 100 ms frame. Clocks must be synchronized
# (NTP) for the server to match events heard by different arrays.
#
# The window is a trade off. The network sees --window seconds of context
# for every decision: more context, better decisions; but also more audio
# kept in memory and more computation per step. 0.5 seconds is the default.
#
# Privacy. The audio never leaves this process and is never written to
# disk: only the events above do. The only place where audio lives for
# more than one iteration is the ring buffer, which is overwritten in
# place, so audio older than --window seconds is gone. That much is a real
# guarantee. Let's be honest about the rest: the temporaries that numpy
# and PyTorch allocate while computing features and running the network
# are freed but not wiped, and the freed memory may hold fragments of
# signal until it is reused. Filling a few arrays with zeros from Python
# can't change this, so we don't pretend: the protections that matter are
# that there is no path for audio to the network or to the disk, and that
# the window is short.
#
# Model updates. Copy the new model next to the old one, then rename it
# over the old file (rename is atomic, so the agent never sees half a
# file). The agent checks the modification time every few seconds and
# switches model between two iterations. No update protocol, no daemon.
#
# Network outages. Messages are published with QoS 1; while the broker is
# unreachable paho keeps them in memory, up to --queue messages, and sends
# them when the connection is back. For longer outages run a local broker
# on the device (mosquitto with a bridge to the server's broker) and point
# --broker at localhost: the local broker stores and forwards.
#
# See LICENSE for copyright and license information.

import argparse
import glob
import json
import os
import signal
import sys
import time

import numpy as np

import accdoa
import util
from features import (CHANNELS, FRAMES_PER_LABEL, LABEL_SAMPLES, MEL_BANDS,
                      SAMPLE_RATE, decode_foa, encode_foa, features,
                      plane_wave, read_wav)
from util import log, LL_DEBUG, LL_NOTICE, LL_WARNING

# -----------------------------------------------------------------------------
# Audio sources
# -----------------------------------------------------------------------------

# All the sources have the same interface: read() returns the next 100 ms
# of capsule signals, (4, LABEL_SAMPLES) float32, in A-format.

# The real thing: a four channel capture device, through PortAudio.
class Microphone:
    def __init__(self, device):
        import sounddevice
        self.stream = sounddevice.InputStream(
            device=device, channels=4, samplerate=SAMPLE_RATE,
            blocksize=LABEL_SAMPLES, dtype='float32')
        self.stream.start()

    def read(self):
        data, overflowed = self.stream.read(LABEL_SAMPLES)
        if overflowed:
            log(LL_WARNING, 'Audio input overflow: we are too slow, '
                'audio was lost')
        return data.T

# A plane wave of white noise from a fixed direction, paced in real time.
# To test everything after the microphone without a microphone.
class FakeMicrophone:
    def __init__(self, azimuth, elevation):
        self.direction = accdoa.unit_vector(azimuth, elevation)
        self.rng = np.random.default_rng()
        self.next = time.monotonic()

    def read(self):
        self.next += LABEL_SAMPLES / SAMPLE_RATE
        time.sleep(max(0, self.next - time.monotonic()))
        foa = plane_wave(self.direction, LABEL_SAMPLES, self.rng)
        return decode_foa(foa)

# Replay a FOA recording (DCASE format, ACN channel order) in real time,
# looping. The best way to see a trained model at work before installing
# anything: replay a validation file and watch the events.
class Replay:
    def __init__(self, path):
        audio, rate = read_wav(path)
        if rate != SAMPLE_RATE or audio.shape[0] != 4:
            raise SystemExit('%s: expected 4 channels at %d Hz' %
                             (path, SAMPLE_RATE))
        self.capsules = decode_foa(audio[[0, 3, 1, 2]])
        self.pos = 0
        self.next = time.monotonic()

    def read(self):
        self.next += LABEL_SAMPLES / SAMPLE_RATE
        time.sleep(max(0, self.next - time.monotonic()))
        if self.pos + LABEL_SAMPLES > self.capsules.shape[1]:
            self.pos = 0
        block = self.capsules[:, self.pos:self.pos + LABEL_SAMPLES]
        self.pos += LABEL_SAMPLES
        return block

# -----------------------------------------------------------------------------
# Inference engines
# -----------------------------------------------------------------------------

# Both engines take features (1, CHANNELS, frames, MEL_BANDS) and return
# the network output (1, frames/10, classes, TRACKS, 3) as numpy arrays,
# and have a 'classes' attribute with the class names.

# PyTorch on the CPU. One thread by default, which sounds wrong and isn't:
# the input is tiny (half a second of audio, batch of one) and spreading
# such small operations over many threads costs more than it gives. On a
# 12 core laptop the default model takes 160 ms with 12 threads, too slow
# for a 100 ms budget, and 18 ms with one. Measure before changing it.
class TorchEngine:
    def __init__(self, path, threads):
        import torch
        import model
        torch.set_num_threads(threads)
        self.torch = torch
        self.net = model.load(path)
        self.classes = self.net.config['classes']

    def __call__(self, x):
        with self.torch.no_grad():
            return self.net(self.torch.from_numpy(x)).numpy()

# A TensorRT engine built from the ONNX export (see the README), on a
# Jetson. Buffers are allocated once: the input shape never changes. The
# class names are read from a text file, by default the one train.py
# --export wrote next to the ONNX file: same name, '.classes' extension.
#
# This path needs NVIDIA hardware and is not exercised by the tests.
class TensorRTEngine:
    def __init__(self, path, classes, frames):
        import tensorrt as trt
        import pycuda.autoinit  # noqa: F401 -- creates the CUDA context.
        import pycuda.driver as cuda
        self.cuda = cuda
        with open(classes or os.path.splitext(path)[0] + '.classes') as f:
            self.classes = [line.strip() for line in f if line.strip()]
        with open(path, 'rb') as f:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        shape = (1, CHANNELS, frames, MEL_BANDS)
        self.context.set_input_shape('features', shape)
        self.input = cuda.pagelocked_empty(shape, np.float32)
        self.output = cuda.pagelocked_empty(
            tuple(self.context.get_tensor_shape('accdoa')), np.float32)
        self.d_input = cuda.mem_alloc(self.input.nbytes)
        self.d_output = cuda.mem_alloc(self.output.nbytes)
        self.context.set_tensor_address('features', int(self.d_input))
        self.context.set_tensor_address('accdoa', int(self.d_output))
        self.stream = cuda.Stream()

    def __call__(self, x):
        self.input[...] = x
        self.cuda.memcpy_htod_async(self.d_input, self.input, self.stream)
        self.context.execute_async_v3(self.stream.handle)
        self.cuda.memcpy_dtoh_async(self.output, self.d_output, self.stream)
        self.stream.synchronize()
        return self.output.copy()

def load_engine(args, frames):
    if args.model.endswith(('.engine', '.plan')):
        return TensorRTEngine(args.model, args.classes, frames)
    return TorchEngine(args.model, args.threads)

# -----------------------------------------------------------------------------
# Health
# -----------------------------------------------------------------------------

# Temperatures and memory, from sysfs and /proc. Fields that can't be read
# (on a laptop, say) are simply missing from the result.
def health():
    h = {}
    for zone in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):
        try:
            with open(zone + '/type') as f:
                kind = f.read().strip().lower()
            with open(zone + '/temp') as f:
                celsius = int(f.read()) / 1000
        except (OSError, ValueError):
            continue
        if 'cpu' in kind:
            h.setdefault('cpu_temp', celsius)
        elif 'gpu' in kind:
            h.setdefault('gpu_temp', celsius)
    try:
        with open('/proc/meminfo') as f:
            info = {l.split(':')[0]: int(l.split()[1]) for l in f}
        h['mem_used_mb'] = (info['MemTotal'] - info['MemAvailable']) // 1024
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return h

# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------

def run(args):
    labels_per_window = round(args.window * 10)
    if labels_per_window < 1:
        raise SystemExit('--window must be at least 0.1 seconds')
    frames = labels_per_window * FRAMES_PER_LABEL
    engine = load_engine(args, frames)
    model_mtime = os.stat(args.model).st_mtime
    log(LL_NOTICE, 'Model %s loaded, %d classes', args.model,
        len(engine.classes))

    if args.fake_audio:
        azimuth, elevation = (float(v) for v in args.fake_audio.split(','))
        source = FakeMicrophone(azimuth, elevation)
    elif args.replay:
        source = Replay(args.replay)
    else:
        source = Microphone(args.audio_device)

    client = None
    if args.broker:
        import paho.mqtt.client as mqtt
        # Publish results meaning "sent" or "not connected, queued for
        # later". Anything else means the queue is full.
        accepted = (mqtt.MQTT_ERR_SUCCESS, mqtt.MQTT_ERR_NO_CONN)
        client = util.mqtt_connect(args.broker, 'edge-' + args.id, args.tls,
                                   queue=args.queue)
    topic = 'dt/edge/%s/predictions' % args.id

    ring = np.zeros((4, labels_per_window * LABEL_SAMPLES), np.float32)
    frame_idx = published = dropped = 0
    latency = []
    status = {}
    last_report = last_check = time.monotonic()
    try:
        while True:
            block = source.read()
            now = time.time()
            ring[:, :-LABEL_SAMPLES] = ring[:, LABEL_SAMPLES:]
            ring[:, -LABEL_SAMPLES:] = block

            t0 = time.perf_counter()
            x = features(encode_foa(ring))[None]
            t1 = time.perf_counter()
            out = engine(x)
            t2 = time.perf_counter()
            events = accdoa.decode(out[0, -1], args.threshold)
            latency.append((t2 - t0) * 1000)

            if frame_idx % 10 == 0:
                status = health()
            if events:
                payload = {
                    'device_id': args.id,
                    'timestamp': util.iso_time(now),
                    'frame_idx': frame_idx,
                    'predictions': [
                        {'class': engine.classes[c],
                         'confidence': round(confidence, 3),
                         'vector': [round(float(v), 4) for v in vector]}
                        for c, confidence, vector in events],
                    'telemetry': dict(status,
                                      inference_ms=round((t2 - t1) * 1000, 1)),
                }
                text = json.dumps(payload)
                log(LL_DEBUG, '%s', text)
                if client:
                    rc = client.publish(topic, text, qos=1).rc
                    if rc in accepted:
                        published += 1
                    else:
                        dropped += 1
                else:
                    print(text, flush=True)
            frame_idx += 1

            # Once a minute say how we are doing, so that a slow device
            # shows up in the logs before it starts losing audio.
            mono = time.monotonic()
            if mono - last_report >= 60:
                log(LL_NOTICE, '%d frames, %d messages, %d dropped, '
                    'processing %.1f ms average, %.1f ms max',
                    frame_idx, published, dropped, np.mean(latency),
                    np.max(latency))
                latency, last_report = [], mono

            if mono - last_check >= 5:
                last_check = mono
                try:
                    mtime = os.stat(args.model).st_mtime
                except OSError:
                    mtime = model_mtime     # Being replaced: try later.
                if mtime != model_mtime:
                    try:
                        engine = load_engine(args, frames)
                        log(LL_NOTICE, 'New model %s loaded', args.model)
                    except Exception as e:
                        log(LL_WARNING, 'Can\'t load the new model, keeping '
                            'the old one: %s', e)
                    model_mtime = mtime
    finally:
        ring.fill(0)
        if client:
            client.loop_stop()
            client.disconnect()

def main():
    p = argparse.ArgumentParser(description='SELD edge agent.')
    p.add_argument('--model', required=True,
                   help='model.pt (PyTorch) or model.engine (TensorRT)')
    p.add_argument('--classes', help='class names file for TensorRT '
                   'engines (default: model.classes next to the engine)')
    p.add_argument('--id', default='ARRAY_01', help='device id')
    p.add_argument('--broker', help='MQTT broker host[:port]; without it '
                   'events are printed on standard output')
    p.add_argument('--tls', help='ca.pem or ca.pem,cert.pem,key.pem')
    p.add_argument('--queue', type=int, default=10000,
                   help='messages kept while the broker is unreachable')
    p.add_argument('--audio-device', help='capture device (sounddevice '
                   'name or number)')
    p.add_argument('--fake-audio', metavar='AZIMUTH,ELEVATION',
                   help='no microphone: noise from this direction')
    p.add_argument('--replay', metavar='FOA.wav',
                   help='no microphone: replay a FOA recording')
    p.add_argument('--window', type=float, default=0.5,
                   help='seconds of audio the network sees')
    p.add_argument('--threshold', type=float, default=0.5,
                   help='minimum confidence of a reported event')
    p.add_argument('--threads', type=int, default=1,
                   help='CPU threads for PyTorch models (see TorchEngine)')
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()

    util.role = 'E'
    if args.verbose:
        util.verbosity = LL_DEBUG
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        run(args)
    except KeyboardInterrupt:
        pass

if __name__ == '__main__':
    main()
