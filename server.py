# server.py -- Collect the events heard by the arrays, place them in the
# building, keep the history, answer over HTTP.
#
#   python3 server.py --broker localhost --building plant.ifc
#
# One process does all the work:
#
#   MQTT thread    dt/edge/+/predictions -> check -> predictions table
#                                        -> fusion: where is the source?
#                                        -> locations table
#                  dt/vision/+/tracks    -> last known positions, in memory
#
#   HTTP threads   a small JSON API, see the ROUTES table at the end.
#
# Everything is stored in one SQLite file (WAL mode, so readers don't
# block the writer). The arrays send at most ten small messages per second
# each, so even a hundred arrays are a thousand inserts per second at the
# worst moment, and SQLite on a normal disk does far more than that. When
# a single file stops being enough the schema is simple enough to move to
# PostgreSQL in an afternoon; there is no reason to start there.
#
# Fusion. For every class, the server remembers the last direction heard
# by every array (only the most confident one, if an array hears two
# sources of the same class). When an array reports a class:
#
#  - if other arrays heard the same class within --window seconds, the
#    rays are intersected (geometry.triangulate) and the nearest asset is
#    looked up: if the rays don't meet within --max-residual meters the
#    arrays are probably hearing different sources and nothing is said;
#  - otherwise, if there is a building model, the ray is cast into it and
#    the first asset hit is taken (geometry.raycast).
#
# Locations of the same class are written at most once per --window, unless
# more arrays join in: a raycast is then upgraded to a triangulation at
# once. Arrays not yet placed in the building (no pose, see POST /devices)
# are stored but not used for fusion.
#
# Security. MQTT topics carry the device id, and the server only accepts a
# message whose device_id matches its topic: with broker ACLs allowing each
# client certificate to publish only on its own topic, a device can't speak
# for another. The HTTP API can require a bearer token (--token).
#
# See LICENSE for copyright and license information.

import argparse
import hmac
import json
import sqlite3
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlparse

import numpy as np

import geometry
import rag
import util
from util import log, LL_DEBUG, LL_NOTICE, LL_WARNING

SCHEMA = '''
CREATE TABLE IF NOT EXISTS devices (
    id TEXT PRIMARY KEY,
    name TEXT,
    pose TEXT,                  -- JSON: 16 numbers, the 4x4 matrix taking
                                -- array coordinates to building ones
    last_seen REAL,             -- Unix time of the last message
    telemetry TEXT              -- JSON: the last telemetry received
);
CREATE TABLE IF NOT EXISTS predictions (
    time REAL NOT NULL,
    device TEXT NOT NULL,
    frame INTEGER,
    class TEXT NOT NULL,
    confidence REAL NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL   -- array frame
);
CREATE INDEX IF NOT EXISTS predictions_by_time ON predictions (time);
CREATE TABLE IF NOT EXISTS locations (
    id INTEGER PRIMARY KEY,
    time REAL NOT NULL,
    class TEXT NOT NULL,
    x REAL, y REAL, z REAL,     -- building frame
    method TEXT NOT NULL,       -- 'triangulation' or 'raycast'
    residual REAL,              -- meters, triangulation only
    devices TEXT NOT NULL,      -- comma separated ids
    asset TEXT,
    asset_name TEXT,
    asset_type TEXT,
    distance REAL               -- meters from the asset
);
CREATE INDEX IF NOT EXISTS locations_by_time ON locations (time);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY,
    time REAL NOT NULL,
    location INTEGER,
    event TEXT NOT NULL,        -- JSON: what the model was told
    text TEXT NOT NULL,
    sources TEXT                -- JSON: the excerpts used
);
'''

config = None           # Command line options.
building = None         # The building mesh, if --building was given.
recent = {}             # class -> {device -> (time, confidence, origin,
                        # direction)}. Only touched by the MQTT thread.
last_location = {}      # class -> (time, number of devices). Same.
tracks = {}             # camera -> (time received, list of tracks).
_local = threading.local()

# Every thread gets its own connection: SQLite connections can't be shared
# between threads, and opening one costs much less than an HTTP request.
def database():
    db = getattr(_local, 'db', None)
    if db is None:
        db = sqlite3.connect(config.db, timeout=30)
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=NORMAL')
        _local.db = db
    return db

# -----------------------------------------------------------------------------
# Ingestion and fusion
# -----------------------------------------------------------------------------

# Validate a predictions message and store it. Raises ValueError (or
# KeyError, TypeError) on malformed messages, which the caller logs.
def handle_predictions(device, raw):
    msg = json.loads(raw)
    if msg.get('device_id') != device:
        raise ValueError('device_id %r does not match the topic' %
                         msg.get('device_id'))
    t = util.parse_time(msg['timestamp'])
    events = []
    for p in msg['predictions']:
        vector = [float(v) for v in p['vector']]
        confidence = float(p['confidence'])
        if len(vector) != 3 or not np.all(np.isfinite(vector)) or \
           not np.linalg.norm(vector) > 0 or not 0 <= confidence <= 1:
            raise ValueError('bad prediction %r' % p)
        events.append((str(p['class']), confidence, vector))
    telemetry = msg.get('telemetry')

    db = database()
    with db:
        db.execute('INSERT INTO devices (id, last_seen, telemetry) '
                   'VALUES (?, ?, ?) ON CONFLICT (id) DO UPDATE SET '
                   'last_seen = excluded.last_seen, telemetry = '
                   'coalesce(excluded.telemetry, telemetry)',
                   (device, t, json.dumps(telemetry) if telemetry else None))
        db.executemany('INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?)',
                       [(t, device, msg.get('frame_idx'), cls, conf, *v)
                        for cls, conf, v in events])
    fuse(db, device, t, events)

# Update what every array is hearing and, if it's time, write a location
# for every class in 'events'. See the comment at the top of the file.
def fuse(db, device, t, events):
    row = db.execute('SELECT pose FROM devices WHERE id = ?',
                     (device,)).fetchone()
    if not row or not row[0]:
        return
    pose = np.array(json.loads(row[0])).reshape(4, 4)

    strongest = {}
    for cls, confidence, vector in events:
        if cls not in strongest or confidence > strongest[cls][0]:
            strongest[cls] = (confidence, vector)

    for cls, (confidence, vector) in strongest.items():
        origin, direction = geometry.ray(pose, vector)
        heard = recent.setdefault(cls, {})
        heard[device] = (t, confidence, origin, direction)
        for d in [d for d, o in heard.items() if abs(t - o[0]) > config.window]:
            del heard[d]
        last_t, last_n = last_location.get(cls, (0, 0))
        if abs(t - last_t) < config.window and len(heard) <= last_n:
            continue
        where = locate(heard)
        if where:
            store_location(db, t, cls, where)
            last_location[cls] = (t, len(where['devices']))

# Where is the source heard by 'heard' ({device -> observation})? Returns
# a dict with point, method, residual, devices, asset, distance, or None.
def locate(heard):
    devices = sorted(heard)
    if len(devices) >= 2:
        result = geometry.triangulate([heard[d][2] for d in devices],
                                      [heard[d][3] for d in devices],
                                      [heard[d][1] for d in devices])
        if result is None or result[1] > config.max_residual:
            log(LL_DEBUG, 'Arrays %s disagree, no location', devices)
            return None
        point, residual = result
        asset, distance = (geometry.nearest_asset(building, point)
                           if building else (None, None))
        return {'point': point, 'method': 'triangulation',
                'residual': residual, 'devices': devices, 'asset': asset,
                'distance': distance}
    if building:
        t, confidence, origin, direction = heard[devices[0]]
        hits = geometry.raycast(building, origin, direction,
                                config.max_distance)
        if hits:
            return {'point': hits[0]['point'], 'method': 'raycast',
                    'residual': None, 'devices': devices, 'asset': hits[0],
                    'distance': 0.0}
    return None

def store_location(db, t, cls, where):
    asset = where['asset'] or {}
    x, y, z = (float(c) for c in where['point'])
    with db:
        db.execute('INSERT INTO locations (time, class, x, y, z, method, '
                   'residual, devices, asset, asset_name, asset_type, '
                   'distance) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                   (t, cls, x, y, z, where['method'], where['residual'],
                    ','.join(where['devices']), asset.get('id'),
                    asset.get('name'), asset.get('type'), where['distance']))
    log(LL_DEBUG, '%s located by %s at %.2f %.2f %.2f%s', cls,
        where['method'], x, y, z,
        ' near %s' % asset['name'] if asset else '')

# Camera tracks: just remember the last message of every camera.
def handle_tracks(camera, raw):
    msg = json.loads(raw)
    if not isinstance(msg.get('tracks'), list):
        raise ValueError('no tracks list')
    tracks[camera] = (time.time(), msg['tracks'])

# paho calls this from its network thread. An exception escaping from here
# would kill that thread, and with it the ingestion, so nothing escapes.
def on_message(client, userdata, msg):
    try:
        parts = msg.topic.split('/')
        if len(parts) != 4:
            raise ValueError('unexpected topic')
        if parts[1] == 'edge':
            handle_predictions(parts[2], msg.payload)
        elif parts[1] == 'vision':
            handle_tracks(parts[2], msg.payload)
    except (ValueError, KeyError, TypeError) as e:
        log(LL_WARNING, 'Bad message on %s: %s', msg.topic, e)
    except Exception:
        log(LL_WARNING, 'Error handling message on %s:\n%s', msg.topic,
            traceback.format_exc())

def on_connect(client):
    client.subscribe('dt/edge/+/predictions', qos=1)
    client.subscribe('dt/vision/+/tracks', qos=0)

# Once an hour, forget predictions and locations older than --retention
# days. Reports are kept: they are few, and they are the record of what
# was done.
def housekeeping():
    while True:
        limit = time.time() - config.retention * 86400
        db = database()
        with db:
            p = db.execute('DELETE FROM predictions WHERE time < ?',
                           (limit,)).rowcount
            l = db.execute('DELETE FROM locations WHERE time < ?',
                           (limit,)).rowcount
        if p or l:
            log(LL_NOTICE, 'Expired %d predictions and %d locations', p, l)
        time.sleep(3600)

# -----------------------------------------------------------------------------
# HTTP API
# -----------------------------------------------------------------------------

# Raised by API functions to answer with an error.
class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status

# Times in query strings can be Unix times or ISO 8601 strings.
def query_time(q, key):
    if key not in q:
        return None
    try:
        return float(q[key])
    except ValueError:
        try:
            return util.parse_time(q[key])
        except ValueError:
            raise ApiError(400, 'bad time %r' % q[key])

def query_number(q, key, default, kind=float):
    try:
        return kind(q.get(key, default))
    except ValueError:
        raise ApiError(400, 'bad number %r' % q[key])

# Build "WHERE a = ? AND b >= ?" with its arguments from the filters that
# are actually present. Column names come from the code, never from the
# request, so formatting them into the SQL is safe.
def where(filters):
    terms = [(sql, value) for sql, value in filters if value is not None]
    if not terms:
        return '', []
    return ('WHERE ' + ' AND '.join(sql for sql, _ in terms),
            [value for _, value in terms])

def iso(t):
    return util.iso_time(t) if t is not None else None

def device_json(row):
    id, name, pose, last_seen, telemetry = row
    return {'id': id, 'name': name,
            'pose': json.loads(pose) if pose else None,
            'last_seen': iso(last_seen),
            'telemetry': json.loads(telemetry) if telemetry else None}

def location_json(row):
    (id, t, cls, x, y, z, method, residual, devices, asset, asset_name,
     asset_type, distance) = row
    return {'id': id, 'time': iso(t), 'class': cls,
            'point': [x, y, z] if x is not None else None,
            'method': method, 'residual': residual,
            'devices': devices.split(','),
            'asset': {'id': asset, 'name': asset_name, 'type': asset_type,
                      'distance': distance} if asset else None}

def need_building():
    if building is None:
        raise ApiError(409, 'no building model loaded (see --building)')

def device_pose(db, device):
    row = db.execute('SELECT pose FROM devices WHERE id = ?',
                     (device,)).fetchone()
    if not row or not row[0]:
        raise ApiError(404, 'device %r is unknown or has no pose' % device)
    return np.array(json.loads(row[0])).reshape(4, 4)

def body_vector(value):
    try:
        v = [float(c) for c in value]
    except (TypeError, ValueError):
        raise ApiError(400, 'bad vector %r' % (value,))
    if len(v) != 3 or not np.linalg.norm(v) > 0:
        raise ApiError(400, 'bad vector %r' % (value,))
    return v

# GET /health
def api_health(q, body):
    return {'status': 'ok', 'building': building is not None,
            'assets': len(building['assets']) if building else 0}

# GET /devices
def api_devices(q, body):
    rows = database().execute('SELECT id, name, pose, last_seen, telemetry '
                              'FROM devices ORDER BY id')
    return [device_json(row) for row in rows]

# POST /devices {"id": "ARRAY_01", "name": "Pump room, north wall",
#                "position": [x, y, z], "rotation": [roll, pitch, yaw]}
#
# Register an array or update it. The pose can be given as position (meters)
# and rotation (degrees, see geometry.pose_matrix) or as "pose", the 16
# numbers of the matrix. Fields not given are left as they are.
def api_register(q, body):
    if not isinstance(body, dict) or not isinstance(body.get('id'), str):
        raise ApiError(400, 'an "id" is required')
    pose = None
    try:
        if 'pose' in body:
            pose = np.array(body['pose'], dtype=np.float64).reshape(4, 4)
        elif 'position' in body:
            pose = geometry.pose_matrix(body['position'],
                                        body.get('rotation', (0, 0, 0)))
    except (TypeError, ValueError):
        raise ApiError(400, 'bad pose')
    if pose is not None and not np.allclose(
            pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-3):
        raise ApiError(400, 'the pose rotation is not a rotation')
    db = database()
    with db:
        db.execute('INSERT INTO devices (id, name, pose) VALUES (?, ?, ?) '
                   'ON CONFLICT (id) DO UPDATE SET '
                   'name = coalesce(excluded.name, name), '
                   'pose = coalesce(excluded.pose, pose)',
                   (body['id'], body.get('name'),
                    json.dumps(pose.flatten().tolist()) if pose is not None
                    else None))
    row = db.execute('SELECT id, name, pose, last_seen, telemetry FROM '
                     'devices WHERE id = ?', (body['id'],)).fetchone()
    return device_json(row)

# GET /predictions?device=&class=&since=&until=&min_confidence=&limit=
def api_predictions(q, body):
    sql, args = where([('device = ?', q.get('device')),
                       ('class = ?', q.get('class')),
                       ('time >= ?', query_time(q, 'since')),
                       ('time <= ?', query_time(q, 'until')),
                       ('confidence >= ?', query_number(q, 'min_confidence',
                                                        0))])
    limit = min(query_number(q, 'limit', 100, int), 10000)
    rows = database().execute('SELECT * FROM predictions %s ORDER BY time '
                              'DESC LIMIT ?' % sql, args + [limit])
    return [{'time': iso(t), 'device': device, 'frame': frame,
             'class': cls, 'confidence': conf, 'vector': [x, y, z]}
            for t, device, frame, cls, conf, x, y, z in rows]

# GET /locations?class=&since=&until=&limit=
def api_locations(q, body):
    sql, args = where([('class = ?', q.get('class')),
                       ('time >= ?', query_time(q, 'since')),
                       ('time <= ?', query_time(q, 'until'))])
    limit = min(query_number(q, 'limit', 100, int), 10000)
    rows = database().execute('SELECT * FROM locations %s ORDER BY time '
                              'DESC LIMIT ?' % sql, args + [limit])
    return [location_json(row) for row in rows]

# GET /tracks: the last positions seen by every camera in the last five
# seconds.
def api_tracks(q, body):
    now = time.time()
    return {camera: found for camera, (t, found) in list(tracks.items())
            if now - t < 5}

# POST /raycast {"device": "ARRAY_01", "vector": [x, y, z]}
# What does a direction heard by an array point at?
def api_raycast(q, body):
    need_building()
    if not isinstance(body, dict):
        raise ApiError(400, 'a JSON object is required')
    pose = device_pose(database(), body.get('device'))
    origin, direction = geometry.ray(pose, body_vector(body.get('vector')))
    return {'origin': origin.tolist(), 'direction': direction.tolist(),
            'hits': geometry.raycast(building, origin, direction,
                                     config.max_distance)}

# POST /triangulate {"observations": [{"device": "ARRAY_01",
#                    "vector": [x, y, z], "confidence": 0.9}, ...]}
def api_triangulate(q, body):
    if not isinstance(body, dict) or len(body.get('observations', [])) < 2:
        raise ApiError(400, 'at least two observations are required')
    db = database()
    origins, directions, weights, devices = [], [], [], []
    for o in body['observations']:
        origin, direction = geometry.ray(device_pose(db, o.get('device')),
                                         body_vector(o.get('vector')))
        origins.append(origin)
        directions.append(direction)
        weights.append(float(o.get('confidence', 1.0)))
        devices.append(o['device'])
    result = geometry.triangulate(origins, directions, weights)
    if result is None:
        raise ApiError(422, 'the rays are parallel or meet behind an array')
    point, residual = result
    asset, distance = (geometry.nearest_asset(building, point)
                       if building else (None, None))
    return {'point': point.tolist(), 'residual': residual,
            'devices': devices,
            'asset': dict(asset, distance=distance) if asset else None}

# POST /documents {"source": "pump-manual.txt", "text": "...", "page": 3}
# Add (or replace) a document for the reports. For PDF files use rag.py on
# the server machine, which keeps the page numbers.
def api_documents(q, body):
    if not isinstance(body, dict) or not body.get('source') or \
       not isinstance(body.get('text'), str):
        raise ApiError(400, '"source" and "text" are required')
    return {'source': body['source'],
            'chunks': rag.ingest(database(), body['source'],
                                 [(body.get('page'), body['text'])])}

# GET /search?q=...&k=8
def api_search(q, body):
    if not q.get('q'):
        raise ApiError(400, 'the "q" parameter is required')
    return rag.search(database(), q['q'], query_number(q, 'k', 8, int))

# POST /report {"location": 123}
#   or {"class": "valve_leak", "asset": "V-204", "note": "..."}
# Write a maintenance report with the language model. This takes a while
# (tens of seconds), the HTTP client must be patient.
def api_report(q, body):
    if not isinstance(body, dict):
        raise ApiError(400, 'a JSON object is required')
    db = database()
    location = body.get('location')
    if location is not None:
        row = db.execute('SELECT * FROM locations WHERE id = ?',
                         (location,)).fetchone()
        if not row:
            raise ApiError(404, 'no location %r' % location)
        l = location_json(row)
        event = {'class': l['class'], 'time': l['time'],
                 'position (meters, building frame)': l['point'],
                 'located by': l['method'], 'arrays': ', '.join(l['devices']),
                 'triangulation residual (meters)': l['residual']}
        if l['asset']:
            event.update({'asset': l['asset']['name'],
                          'asset_type': l['asset']['type'],
                          'asset id': l['asset']['id'],
                          'distance from asset (meters)':
                              l['asset']['distance']})
        event['note'] = body.get('note')
    elif body.get('class'):
        event = {k: body.get(k) for k in ('class', 'confidence', 'asset',
                                          'asset_type', 'note')}
    else:
        raise ApiError(400, '"location" or "class" is required')
    try:
        text, excerpts = rag.report(db, event, config.llm, config.claude_model)
    except Exception as e:
        raise ApiError(502, 'the language model failed: %s' % e)
    sources = [{'source': e['source'], 'page': e['page']} for e in excerpts]
    with db:
        report_id = db.execute('INSERT INTO reports (time, location, event, '
                               'text, sources) VALUES (?, ?, ?, ?, ?)',
                               (time.time(), location,
                                json.dumps(event, default=str), text,
                                json.dumps(sources))).lastrowid
    return {'id': report_id, 'report': text, 'sources': sources}

# The API, like the command table of Redis: method and path to function.
ROUTES = {
    ('GET', '/health'): api_health,
    ('GET', '/devices'): api_devices,
    ('POST', '/devices'): api_register,
    ('GET', '/predictions'): api_predictions,
    ('GET', '/locations'): api_locations,
    ('GET', '/tracks'): api_tracks,
    ('POST', '/raycast'): api_raycast,
    ('POST', '/triangulate'): api_triangulate,
    ('POST', '/documents'): api_documents,
    ('GET', '/search'): api_search,
    ('POST', '/report'): api_report,
}

MAX_BODY = 16 * 1024 * 1024

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.dispatch('GET')

    def do_POST(self):
        self.dispatch('POST')

    def dispatch(self, method):
        url = urlparse(self.path)
        try:
            if config.token and url.path != '/health':
                auth = self.headers.get('Authorization', '')
                if not hmac.compare_digest(auth, 'Bearer ' + config.token):
                    raise ApiError(401, 'missing or wrong token')
            route = ROUTES.get((method, url.path))
            if route is None:
                raise ApiError(404, 'no such endpoint')
            body = None
            if method == 'POST':
                length = int(self.headers.get('Content-Length') or 0)
                if length > MAX_BODY:
                    raise ApiError(413, 'request too large')
                try:
                    body = json.loads(self.rfile.read(length) or b'null')
                except ValueError:
                    raise ApiError(400, 'the body is not valid JSON')
            status, result = 200, route(dict(parse_qsl(url.query)), body)
        except ApiError as e:
            status, result = e.status, {'error': str(e)}
        except Exception:
            log(LL_WARNING, 'Error in %s %s:\n%s', method, url.path,
                traceback.format_exc())
            status, result = 500, {'error': 'internal error'}
        data = json.dumps(result).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        log(LL_DEBUG, '%s %s', self.address_string(), fmt % args)

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_options(argv=None):
    p = argparse.ArgumentParser(description='SELD server.')
    p.add_argument('--db', default='seld.db')
    p.add_argument('--broker', help='MQTT broker host[:port]')
    p.add_argument('--tls', help='ca.pem or ca.pem,cert.pem,key.pem')
    p.add_argument('--host', default='127.0.0.1', help='HTTP address')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--token', help='require "Authorization: Bearer TOKEN"')
    p.add_argument('--building', help='building model, .ifc or .obj')
    p.add_argument('--window', type=float, default=0.5,
                   help='seconds within which arrays hear "the same" event')
    p.add_argument('--max-residual', type=float, default=1.0,
                   help='meters: rays meeting worse than this are rejected')
    p.add_argument('--max-distance', type=float, default=200.0,
                   help='meters: how far rays are cast')
    p.add_argument('--retention', type=float, default=30,
                   help='days of predictions and locations to keep')
    p.add_argument('--llm', default='claude',
                   help='"claude" or "ollama:MODEL[@http://host:port]"')
    p.add_argument('--claude-model', default=rag.CLAUDE_MODEL)
    p.add_argument('--verbose', action='store_true')
    return p.parse_args(argv)

# Open the database and load the building: everything the API needs,
# without the network. Separate from main() so that tests can use it.
def setup(options):
    global config, building
    config = options
    db = database()
    db.executescript(SCHEMA)
    rag.init(db)
    if config.building:
        building = geometry.load_mesh(config.building)
        log(LL_NOTICE, 'Building %s: %d assets, %d triangles',
            config.building, len(building['assets']),
            len(building['triangles']))

def main():
    options = parse_options()
    util.role = 'S'
    if options.verbose:
        util.verbosity = LL_DEBUG
    setup(options)
    if config.broker:
        util.mqtt_connect(config.broker, 'seld-server', config.tls,
                          on_connect=on_connect, on_message=on_message)
    else:
        log(LL_WARNING, 'No --broker: not receiving events from the arrays')
    threading.Thread(target=housekeeping, daemon=True).start()
    httpd = ThreadingHTTPServer((config.host, config.port), Handler)
    log(LL_NOTICE, 'HTTP API on %s:%d', config.host, config.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass

if __name__ == '__main__':
    main()
