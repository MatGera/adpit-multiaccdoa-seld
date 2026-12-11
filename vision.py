# vision.py -- Follow people and vehicles with a camera and tell the server
# where they are on the floor.
#
#   python3 vision.py --source rtsp://camera-1/stream --camera CAM_01 \
#                     --homography cam1.json --broker localhost
#
# One process per camera. In every frame YOLO finds the objects and its
# tracker (BoT-SORT) keeps their ids stable from frame to frame. The bottom
# center of every box, where the object touches the floor, is mapped to
# floor coordinates with the homography of the camera, and the list is
# published on dt/vision/<camera>/tracks. The server keeps the last list
# of every camera: GET /tracks.
#
# Why the bottom of the box and not its center: the homography describes
# the floor plane only. The center of a standing person is a meter above
# the floor, and mapped as if it were on the floor it would land meters
# away from the person, the more so the more the camera looks towards the
# horizon.
#
# The homography file is JSON. Either the matrix:
#
#   {"matrix": [h11, h12, h13, h21, h22, h23, h31, h32, h33]}
#
# or at least four points on the floor, measured in the image (pixels) and
# on the plan (meters), from which the matrix is computed:
#
#   {"pixels": [[u, v], ...], "world": [[x, y], ...]}
#
# Without a homography the tracks are published in pixels only.
#
# See LICENSE for copyright and license information.

import argparse
import json
import time

import numpy as np

import geometry
import util
from util import log, LL_NOTICE, LL_WARNING

def load_homography(path):
    with open(path) as f:
        spec = json.load(f)
    if 'matrix' in spec:
        return np.array(spec['matrix'], dtype=np.float64).reshape(3, 3)
    return geometry.homography(spec['pixels'], spec['world'])

# Turn one YOLO result into a list of tracks. Boxes without a track id
# (just detected, not yet confirmed by the tracker) are skipped.
def tracks_of(result, H):
    found = []
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return found
    for (x1, y1, x2, y2), track_id, cls, confidence in zip(
            boxes.xyxy.tolist(), boxes.id.int().tolist(),
            boxes.cls.int().tolist(), boxes.conf.tolist()):
        u, v = (x1 + x2) / 2, y2
        floor = geometry.apply_homography(H, u, v) if H is not None else None
        found.append({'id': track_id, 'class': result.names[cls],
                      'confidence': round(confidence, 3),
                      'pixel': [round(u), round(v)],
                      'position': [round(c, 3) for c in floor]
                      if floor else None})
    return found

def run(args):
    from ultralytics import YOLO

    H = load_homography(args.homography) if args.homography else None
    client = None
    if args.broker:
        client = util.mqtt_connect(args.broker, 'vision-' + args.camera,
                                   args.tls)
    topic = 'dt/vision/%s/tracks' % args.camera
    model = YOLO(args.model)
    log(LL_NOTICE, 'Camera %s: %s', args.camera, args.source)

    # Streams break: cameras reboot, networks drop. When the stream ends,
    # wait and start again, forever. The tracker state is reset, so track
    # ids may change after a reconnection.
    while True:
        try:
            for result in model.track(source=args.source, stream=True,
                                      persist=True, verbose=False,
                                      tracker=args.tracker + '.yaml',
                                      conf=args.confidence,
                                      vid_stride=args.stride):
                payload = json.dumps({'camera_id': args.camera,
                                      'timestamp': util.iso_time(time.time()),
                                      'tracks': tracks_of(result, H)})
                if client:
                    client.publish(topic, payload, qos=0)
                else:
                    print(payload, flush=True)
        except Exception as e:
            log(LL_WARNING, 'Camera %s stream error: %s', args.camera, e)
        log(LL_WARNING, 'Camera %s stream ended, retrying in 5 seconds',
            args.camera)
        time.sleep(5)

def main():
    p = argparse.ArgumentParser(description='Camera tracking for the SELD '
                                'server.')
    p.add_argument('--source', required=True,
                   help='RTSP URL, video file or camera index')
    p.add_argument('--camera', required=True, help='camera id')
    p.add_argument('--homography', help='JSON file, see the top of vision.py')
    p.add_argument('--broker', help='MQTT broker host[:port]; without it '
                   'tracks are printed on standard output')
    p.add_argument('--tls', help='ca.pem or ca.pem,cert.pem,key.pem')
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--tracker', default='botsort',
                   help='botsort or bytetrack')
    p.add_argument('--confidence', type=float, default=0.4)
    p.add_argument('--stride', type=int, default=2,
                   help='process one frame every STRIDE')
    args = p.parse_args()
    util.role = 'V'
    try:
        run(args)
    except KeyboardInterrupt:
        pass

if __name__ == '__main__':
    main()
