# Semantic Acoustic Digital Twin

Find faults by their sound, and know where they are.

Microphone arrays installed in a plant listen continuously. On each array a
small computer (an NVIDIA Jetson, or anything that runs PyTorch) runs a sound
event localization and detection (SELD) network: every 100 ms it says *what*
is sounding (a leaking valve, a cavitating pump, a person talking) and *from
which direction*. Only these events, a few hundred bytes of JSON, leave the
device: the audio never does. A server receives the events of all the
arrays, intersects their directions to find the source in the 3D model of the
building, keeps the history, and on request writes a maintenance report with
a language model that has read the plant's manuals.

The network uses the **Multi-ACCDOA** output format, trained with the
**ADPIT** loss, so it can report several overlapping events, even of the same
class.

This is a rewrite. The previous version (eight services, Kafka, gRPC,
Kubernetes and a Next.js dashboard) is in the git history, up to commit
`7e801c0`. See [What changed](#what-changed) for why.

## How it works

```
  MICROPHONE ARRAY (edge.py)          SERVER (server.py)

  4 capsules, 24 kHz                  MQTT dt/edge/<id>/predictions
    -> FOA, features                    -> check, store       (SQLite)
    -> SELD network                     -> fusion: where is it?
    -> events, JSON   --- MQTT --->        2+ arrays: triangulate
                                           1 array:   ray cast into
  CAMERA (vision.py)                                  the building model
    -> YOLO + tracker                   -> locations          (SQLite)
    -> floor positions --- MQTT --->  dt/vision/<id>/tracks (in memory)

                                      HTTP API  <--- you, your dashboards
                                      reports   <--- manuals (rag.py)
                                                ---> Claude or Ollama
```

**The edge.** Every 100 ms the agent reads 100 ms of audio from a tetrahedral
array, converts the capsule signals to first order Ambisonics (W, X, Y, Z),
and computes 7 feature maps over the last half second: the log-mel energy
of the 4 channels and the 3 components of the acoustic intensity vector,
which for a single source points right at it. The network (a SE-ResNet
followed by a Conformer) turns these into, for every class, three vectors:
the direction of each vector is the direction of an event, its length is the
confidence. This is Multi-ACCDOA. Three tracks per class allow up to three
simultaneous events of the same class, and since nothing says which event
goes on which track, the ADPIT loss tries all the sensible assignments and
only counts the best one.

**The server.** Every array has a pose, measured at installation: where it
is and how it's rotated in the building. With it, a direction heard by the
array becomes a ray in the building. When two or more arrays hear the same
class at the same time the server intersects the rays (closed form least
squares, no iterations) and looks up the nearest asset; with only one array
it follows the ray into the building model (IFC, or OBJ for tests) until it
hits something. Everything goes into a single SQLite file.

**The reports.** The manuals are cut into chunks and indexed both by
keywords (SQLite FTS5) and by meaning (sentence embeddings). For a report the
server finds the excerpts relevant to the event and the asset, and asks a
language model to write an assessment, a severity, the actions to take, and
the references.

## Files

Each file starts with a comment explaining what it does and why; that is the
real documentation, this list is the map.

| File | |
|---|---|
| `features.py` | Audio front end: A-format to FOA, STFT, log-mel and intensity vectors. The same code for training and for the edge. |
| `accdoa.py` | The Multi-ACCDOA format: labels for training, decoding of the network output, SELD metrics. numpy only. |
| `model.py` | The network and the ADPIT loss. |
| `train.py` | Training on STARSS23 (or any dataset in the DCASE layout), ONNX export. |
| `edge.py` | The agent running on the device. |
| `geometry.py` | Poses, triangulation, ray casting, building models, homographies. numpy only. |
| `server.py` | MQTT ingestion, fusion, SQLite, HTTP API. |
| `rag.py` | Document search and maintenance reports. Also a command line tool. |
| `vision.py` | Optional: people and vehicles from CCTV cameras, on the floor plan. |
| `util.py` | Logging, time stamps, MQTT connection. |
| `tests/` | `python3 -m pytest` |

## Quick start, without hardware and without a dataset

You need Python 3.12 or newer and an MQTT broker (`brew install mosquitto`,
`apt install mosquitto`, ...).

```sh
pip install -r requirements.txt
mosquitto -p 1883 &

# A model with random weights: its answers mean nothing, but it has the
# right shapes and speed, enough to see every piece working.
python3 train.py --untrained model.pt

# The server, with a building made of a box and a wall (any OBJ will do).
cat > building.obj <<EOF
o pump
v 4 -1 -1
v 6 -1 -1
v 6 1 -1
v 4 1 -1
v 4 -1 1
v 6 -1 1
v 6 1 1
v 4 1 1
f 1 2 3 4
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
EOF
python3 server.py --broker localhost --building building.obj &

# Tell the server where the array is: at the origin, not rotated.
curl -X POST localhost:8000/devices -d '{"id": "ARRAY_01", "position": [0, 0, 0]}'

# An array with a fake microphone: noise from azimuth 0, elevation 0.
python3 edge.py --model model.pt --id ARRAY_01 --broker localhost --fake-audio 0,0 &

curl 'localhost:8000/predictions?limit=5'
curl 'localhost:8000/locations?limit=5'
```

With random weights the classes and directions are random too, so most rays
miss the box and `/locations` may stay empty: what you are checking here is
the plumbing. Without `--broker`, `edge.py` prints the events on standard
output, which is the fastest way to look at what a model does.

## Training

Download STARSS23 (DCASE 2023 Task 3, on Zenodo): `foa_dev` and
`metadata_dev`, unpacked in the same directory. Then:

```sh
pip install torch numpy
python3 train.py --data STARSS23 --out model.pt
```

The first run computes the features of every recording and caches them in
`features-cache/` (delete it if you change `features.py`). After every epoch
the model is scored on the validation recordings, and the best one is saved:

```
T 14 Mar 17:59:28.123 * epoch 12 loss 0.0412 | ER 0.61 F1 0.42 LE 21.3 LR 0.58 SELD 0.437 (312s)
```

ER is the error rate, F1 the location aware F-score (right class and within
20 degrees), LE the mean localization error in degrees, LR the localization
recall, SELD the four combined (lower is better). They are computed on 100 ms
frames: good to compare models with each other, not with published results,
for those use the official DCASE evaluation code.

The default network is big (about 60 million parameters, the ResNet-18 +
8 layers Conformer of the original design): train it on a GPU. `--d-model
256 --layers 4` gives a much smaller one. Training for your own classes:
put your recordings and labels in the same layout and pass `--classes
classes.txt`, one class name per line, in the order of the class indexes
used in the metadata files.

To see a trained model at work before installing anything, replay a
validation recording through the edge agent in real time:

```sh
python3 edge.py --model model.pt --replay STARSS23/foa_dev/dev-test-sony/fold4_room23_mix001.wav
```

## On a Jetson

```sh
# On the training machine (needs: pip install onnx):
python3 train.py --export model.pt model.onnx     # writes model.onnx and model.classes

# On the Jetson:
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
python3 edge.py --model model.engine --id ARRAY_01 --broker server.example.com \
                --tls ca.pem,array01.pem,array01.key
```

The export is for a fixed window of audio, 0.5 seconds unless you pass
`--window` to both `train.py --export` and `edge.py`. The engine needs the
`model.classes` file next to it (or `--classes`). On the Jetson the agent
needs numpy, paho-mqtt, sounddevice and the TensorRT and pycuda bindings that
come with JetPack; torch is not needed.

To update the model, copy the new engine next to the old one and rename it
over it: the agent notices within five seconds and switches between two
frames. For long network outages, run a local mosquitto on the device bridged
to the server's broker, and point `--broker` to localhost.

## The server

```sh
python3 server.py --broker localhost --building plant.ifc --token SECRET
```

| Option | Default | |
|---|---|---|
| `--db` | `seld.db` | the SQLite file |
| `--broker`, `--tls` | | MQTT broker and certificates |
| `--host`, `--port` | `127.0.0.1:8000` | HTTP API |
| `--token` | | require `Authorization: Bearer SECRET` |
| `--building` | | `.ifc` (needs ifcopenshell) or `.obj` |
| `--window` | 0.5 s | events of different arrays closer than this are the same event |
| `--max-residual` | 1 m | rays meeting worse than this are not trusted |
| `--retention` | 30 days | how long predictions and locations are kept |
| `--llm` | `claude` | or `ollama:MODEL[@http://host:11434]` |

### Messages

Arrays publish on `dt/edge/<device id>/predictions`, QoS 1:

```json
{
  "device_id": "ARRAY_04",
  "timestamp": "2026-02-21T17:59:28.100Z",
  "frame_idx": 4201,
  "predictions": [
    {"class": "valve_leak", "confidence": 0.94, "vector": [0.65, 0.70, -0.29]}
  ],
  "telemetry": {"inference_ms": 12.4, "cpu_temp": 52.0, "gpu_temp": 61.0,
                "mem_used_mb": 3072}
}
```

`vector` is a unit vector in the frame of the array: x to the front, y to the
left, z up. The `device_id` must match the topic. Clocks must be synchronized
(NTP): events of different arrays are matched by their time stamps.

Cameras publish on `dt/vision/<camera id>/tracks`, see `vision.py`.

### API

| | |
|---|---|
| `GET /health` | no token needed |
| `GET /devices` | arrays, with pose, last message and telemetry |
| `POST /devices` | register or update an array: `{"id", "name", "position": [x,y,z], "rotation": [roll,pitch,yaw]}` (meters, degrees) or `{"id", "pose": [16 numbers]}` |
| `GET /predictions` | filters: `device`, `class`, `since`, `until`, `min_confidence`, `limit` |
| `GET /locations` | where events were placed: filters `class`, `since`, `until`, `limit` |
| `POST /raycast` | `{"device", "vector"}`: what does this direction point at? |
| `POST /triangulate` | `{"observations": [{"device", "vector", "confidence"}, ...]}` |
| `GET /tracks` | last positions seen by the cameras |
| `POST /documents` | `{"source", "text", "page"}`: add a document for the reports |
| `GET /search?q=` | search the documents |
| `POST /report` | `{"location": 42}` or `{"class", "asset", "note"}`: write a maintenance report |

Times can be given as ISO 8601 or Unix time, and are returned as ISO 8601.
The rotation is applied roll first (around x), then pitch (around y), then
yaw (around z).

## Reports

```sh
pip install anthropic pymupdf sentence-transformers
python3 rag.py --db seld.db ingest manuals/*.pdf     # page numbers are kept
python3 rag.py --db seld.db search "pump cavitation noise"

curl -X POST localhost:8000/report -d '{"location": 42}'
```

Reports are written by Claude Opus 5.5 (`--claude-model` to change it). For
credentials run `ant auth login` once on the server machine, or set
`ANTHROPIC_API_KEY`. Requests ask the API to retry on a fallback model if the
main one declines a request. Where nothing may leave the site, use a local
model instead: `--llm ollama:llama3.3`. E-mail addresses, Italian tax codes
and IBANs are removed from the reports, which tend to be forwarded around.
Without sentence-transformers documents are searched by keywords only.

## Privacy and security

- **Audio** never leaves the edge process and is never written to disk. It
  lives in a ring buffer of `--window` seconds (0.5 by default) that is
  overwritten in place. The temporaries of the feature and network code are
  freed but not wiped: Python can't promise more, so the README doesn't
  either. The protections that matter are the absence of any path for audio
  to the network or to the disk, and the short window.
- **Devices** should authenticate with client certificates (`--tls
  ca.pem,cert.pem,key.pem`), one per array, with the device id as common
  name. With mosquitto, `use_identity_as_username true` and an ACL line
  `pattern write dt/edge/%u/predictions` let every array publish only as
  itself, and the server rejects messages whose `device_id` doesn't match
  the topic.
- **The HTTP API** listens on 127.0.0.1 by default. To expose it, use
  `--token` and put it behind a reverse proxy with TLS.

## What changed

The previous version described a large system, and most of it didn't work.
A few examples, because they explain the choices of this version:

- The loss called ADPIT was not ADPIT: it chose one track assignment for the
  whole batch instead of one per frame and class, and did not use the
  duplicated targets that are the point of the method.
- Training could not run: the data loader it imported did not exist, and
  the network pooled time by 32 while labels are every 10 frames, with the
  outputs simply cut to the shorter length.
- The edge fed the network audio at 48 kHz for a model trained at 24 kHz,
  10 feature channels to a network built for 7, and without a TensorRT
  engine it used a placeholder model that replaced the input with zeros.
- The gRPC services never registered their servicers, the API gateway
  returned hard-coded placeholder answers, and the vector search queried
  columns and tables that the migrations didn't create.

So this version keeps the ideas and throws away the machinery. Kafka,
TimescaleDB, pgvector, Redis, gRPC, protobuf, Pydantic and Zod schemas
describing the same message twice, Kubernetes, Pulumi, Turborepo and the
Next.js dashboard are gone. The services are three programs talking MQTT,
the database is a file. Each removed piece can come back the day a measured
need asks for it, which is much easier than removing it once it's there.
The mobile mapping module, which returned a hard-coded "floor" segmentation,
and the OTA and certificate services, replaced by renaming a file and by
the broker's own TLS, are gone too.

## Code style

The code follows the spirit of Redis, as written by Salvatore Sanfilippo
(antirez): code is written to be read.

- Few files, each about one thing, readable top to bottom, starting with a
  comment that explains the design and the reasons behind it.
- Comments say why, and describe the algorithm before the code that
  implements it. A function whose purpose is not obvious has a comment.
- Plain functions and plain data (arrays, tuples, dicts). A class only when
  there is state to keep, such as an inference engine or an audio source.
- Dependencies only when they pay for themselves: the standard library has
  an HTTP server, SQLite and a WAV reader; numpy can intersect a ray with a
  million triangles.
- No defensive layers for problems we don't have. When something can't
  work, fail loudly; when something is not done, say so in a comment.
- Logging like Redis: `pid:role date mark message`, one line per event.
- Tests check behavior that matters (the intensity vectors point to the
  source, the loss doesn't care about track order, the arrays triangulate
  on the pump), not the implementation.

## Tests

```sh
python3 -m pytest
```

They need numpy, torch (the model tests are skipped without it) and
paho-mqtt, and take a few seconds. Not covered: the TensorRT engine and the
real microphone (they need the hardware), IFC loading (needs ifcopenshell
and an IFC file), and `vision.py` (needs ultralytics and a video).

## License

Apache 2.0, see LICENSE.
