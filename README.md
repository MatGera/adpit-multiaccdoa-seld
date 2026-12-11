# Semantic Acoustic Digital Twin

Find faults in a plant by their sound, and know where they are.

Microphone arrays listen continuously. Next to each array a small computer
(a Jetson, or anything that runs PyTorch) runs a sound event localization
and detection network: every 100 ms it says what is sounding and from which
direction. Only these events, a few hundred bytes of JSON, leave the device.
The audio never does.

A server collects the events of all the arrays, intersects their directions
to find the source in the 3D model of the building, keeps the history in
SQLite, and can write a maintenance report with a language model that has
read the plant manuals.

The network outputs Multi-ACCDOA vectors and is trained with the ADPIT loss,
so it can report overlapping events, even of the same class.

This is a rewrite. The previous version is in the git history, up to commit
7e801c0.

## How it works

```
array:   capsules -> FOA -> features -> network -> events ---MQTT--> server
camera:  frames -> YOLO + tracker -> floor positions -------MQTT--> server
server:  events -> SQLite -> triangulation or ray casting -> locations
         HTTP API, reports from the manuals
```

The edge agent reads 100 ms of audio at a time from a tetrahedral array,
converts it to first order Ambisonics, and computes 7 feature maps over the
last half second: the log-mel energy of the 4 channels and the 3 components
of the acoustic intensity vector, which points at the source. The network,
a SE-ResNet followed by a Conformer, outputs three vectors per class: the
direction of a vector is the direction of an event, its length is the
confidence.

Every array has a pose, measured at installation. With it a direction
becomes a ray in the building. When two or more arrays hear the same class
at the same time the server intersects the rays and looks up the nearest
asset. With a single array it follows the ray into the building model until
it hits something.

Each source file starts with a comment that explains it in detail.

```
features.py   audio front end, the same for training and edge
accdoa.py     Multi-ACCDOA labels, decoding, metrics
model.py      the network and the ADPIT loss
train.py      training and ONNX export
edge.py       the agent running next to the microphones
geometry.py   poses, triangulation, ray casting, homographies
server.py     MQTT ingestion, fusion, SQLite, HTTP API
rag.py        document search and maintenance reports
vision.py     optional, people and vehicles from cameras
util.py       logging, time, MQTT
```

## Trying it

You need Python 3.12 and an MQTT broker, for example mosquitto.

```sh
pip install -r requirements.txt
mosquitto -p 1883 &

# A model with random weights. Its answers mean nothing,
# but every piece can be seen working.
python3 train.py --untrained model.pt

python3 server.py --broker localhost &
curl -X POST localhost:8000/devices -d '{"id": "ARRAY_01", "position": [0, 0, 0]}'

# No microphone: noise from azimuth 0, elevation 0.
python3 edge.py --model model.pt --id ARRAY_01 --broker localhost --fake-audio 0,0 &

curl 'localhost:8000/predictions?limit=5'
```

With `--building plant.ifc` (or any `.obj` file) the server also places the
events in the building. Without `--broker`, `edge.py` prints the events
instead of sending them.

## Training

Download STARSS23 (DCASE 2023 task 3) from Zenodo, `foa_dev` and
`metadata_dev`, in the same directory. Then:

```sh
python3 train.py --data STARSS23 --out model.pt
```

Features are cached in `features-cache/`: delete it if you change
`features.py`. After each epoch the model is scored on the validation set
and the best one is saved. The metrics are computed on 100 ms frames, good
to compare models with each other, not with published results.

The default network is the one of the original design, about 60M
parameters: train it on a GPU. `--d-model 256 --layers 4` gives a smaller
one. For your own classes use the same layout and pass `--classes`, a file
with one name per line.

To watch a trained model at work, replay a recording through the agent:

```sh
python3 edge.py --model model.pt --replay STARSS23/foa_dev/dev-test-sony/fold4_room23_mix001.wav
```

## On a Jetson

```sh
python3 train.py --export model.pt model.onnx     # also writes model.classes
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
python3 edge.py --model model.engine --id ARRAY_01 --broker server --tls ca.pem,array01.pem,array01.key
```

The engine is built for half a second of audio. To change it pass the same
`--window` to the export and to `edge.py`. Keep `model.classes` next to the
engine. PyTorch is not needed on the device.

To update the model, copy the new file next to the old one and rename it
over it. The agent notices within a few seconds.

## The server

```sh
python3 server.py --broker localhost --building plant.ifc --token SECRET
```

Arrays publish on `dt/edge/<id>/predictions`:

```json
{"device_id": "ARRAY_04", "timestamp": "2026-02-21T17:59:28.100Z", "frame_idx": 4201,
 "predictions": [{"class": "valve_leak", "confidence": 0.94, "vector": [0.65, 0.70, -0.29]}],
 "telemetry": {"inference_ms": 12.4, "cpu_temp": 52.0}}
```

The vector is a unit vector in the frame of the array: x front, y left, z
up. Clocks must be synchronized with NTP, since the events of different
arrays are matched by time.

The HTTP API:

```
GET  /health
GET  /devices
POST /devices        {"id", "name", "position": [x,y,z], "rotation": [roll,pitch,yaw]}
GET  /predictions    ?device= &class= &since= &until= &min_confidence= &limit=
GET  /locations      ?class= &since= &until= &limit=
POST /raycast        {"device", "vector"}
POST /triangulate    {"observations": [{"device", "vector", "confidence"}]}
GET  /tracks
POST /documents      {"source", "text", "page"}
GET  /search         ?q=
POST /report         {"location": 42} or {"class", "asset", "note"}
```

Positions are in meters, rotations in degrees, applied as roll, pitch, yaw.
Times are ISO 8601 or Unix time. `python3 server.py --help` lists the
options.

## Reports

```sh
python3 rag.py --db seld.db ingest manuals/*.pdf
curl -X POST localhost:8000/report -d '{"location": 42}'
```

Reports are written by Claude (log in once with `ant auth login`, or set
`ANTHROPIC_API_KEY`), or by a local model with `--llm ollama:llama3.3` when
nothing may leave the site. PDFs need pymupdf. With sentence-transformers
installed the search also uses embeddings, otherwise only keywords.

## Privacy and security

Audio never leaves the edge process and is never written to disk. It lives
in a ring buffer of half a second, overwritten in place. Temporary copies
made while computing are freed but not wiped: Python can't promise more.

Arrays should use client certificates, one per device, with the device id
as common name. With mosquitto, `use_identity_as_username true` and the ACL
line `pattern write dt/edge/%u/predictions` let each array publish only as
itself, and the server rejects messages whose device id doesn't match the
topic.

The HTTP API listens on 127.0.0.1. To expose it use `--token` and a reverse
proxy with TLS.

## What changed

The previous version described eight services, but most of it didn't work:
the loss was not ADPIT, training could not run, the edge fed the model audio
at the wrong sample rate and with the wrong number of channels, and the
services answered with placeholders. This version keeps the ideas and drops
the machinery: Kafka, gRPC, TimescaleDB, pgvector, Redis, Kubernetes, Pulumi
and the Next.js dashboard. Any of them can come back when a real need shows
up.

The code tries to follow the style of Redis by antirez: few files, comments
that say why, plain functions, few dependencies.

## Tests

```sh
python3 -m pytest
```

Not covered: TensorRT, a real microphone, IFC files, `vision.py`.

## License

Apache 2.0.
