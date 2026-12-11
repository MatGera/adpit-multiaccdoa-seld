# Semantic Acoustic Digital Twin

Find what is making a sound in a plant, and where it is.

Every microphone array has a small computer next to it (a Jetson, or
anything that runs PyTorch) running a sound event localization and
detection network: an SE-ResNet followed by a Conformer, with
Multi-ACCDOA output, trained with the ADPIT loss. Every 100 ms it sends
over MQTT what it heard and from which direction. The audio never leaves
the device.

The server collects these events, intersects the directions heard by
different arrays to find the source in the building model (IFC or OBJ),
and keeps everything in a SQLite file. It can also write maintenance
reports, using the plant manuals and a language model.

The code is a few Python files, each starting with a comment that
explains how it works:

    features.py   audio front end, the same for training and edge
    accdoa.py     Multi-ACCDOA labels, decoding, metrics
    model.py      the network and the ADPIT loss
    train.py      training on STARSS23, ONNX export
    edge.py       the agent next to the microphones
    geometry.py   triangulation and ray casting
    server.py     MQTT ingestion, SQLite, HTTP API
    rag.py        manuals search and reports
    vision.py     optional camera tracking

You need Python 3.12, the packages in requirements.txt and an MQTT
broker such as mosquitto. To train on STARSS23:

    python3 train.py --data STARSS23 --out model.pt

To try without training, `python3 train.py --untrained model.pt` writes
a model with random weights. Then run the server, tell it where the
array is, and start the array (`--fake-audio 0,0` if there is no
microphone):

    python3 server.py --broker localhost --building plant.ifc
    curl -X POST localhost:8000/devices -d '{"id": "A1", "position": [0, 0, 0]}'
    python3 edge.py --model model.pt --id A1 --broker localhost

On a Jetson, export the model and build a TensorRT engine:

    python3 train.py --export model.pt model.onnx
    trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
    python3 edge.py --model model.engine --id A1 --broker server

The message format is described at the top of edge.py, the HTTP API at
the end of server.py. Reports use Claude through ANTHROPIC_API_KEY, or a
local model with `--llm ollama:MODEL`. Every program has `--help`, and
`python3 -m pytest` runs the tests.

Released under the Apache 2.0 license.
