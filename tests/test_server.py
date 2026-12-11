# Tests for server.py: ingestion, fusion and the HTTP API, with a real
# HTTP server on a free port. MQTT is not needed: messages are handed to
# the same function the MQTT callback calls.

import json
import os
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

import geometry
import rag
import server
import util
from test_geometry import CUBE_AND_WALL

@pytest.fixture
def api():
    rag._embedder = False               # Keyword search only, no downloads.
    with tempfile.TemporaryDirectory() as tmp:
        building = os.path.join(tmp, 'building.obj')
        with open(building, 'w') as f:
            f.write(CUBE_AND_WALL)
        server._local.__dict__.clear()
        server.recent.clear()
        server.last_location.clear()
        server.setup(server.parse_options(
            ['--db', os.path.join(tmp, 'test.db'), '--building', building,
             '--token', 'secret']))
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        yield 'http://127.0.0.1:%d' % httpd.server_address[1]
        httpd.shutdown()
        httpd.server_close()
        server._local.__dict__.clear()

def call(base, method, path, body=None, token='secret'):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data, method=method)
    if token:
        request.add_header('Authorization', 'Bearer ' + token)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

def message(device, t, vector, cls='pump_cavitation', confidence=0.9):
    return json.dumps({'device_id': device, 'timestamp': util.iso_time(t),
                       'frame_idx': 1,
                       'predictions': [{'class': cls,
                                        'confidence': confidence,
                                        'vector': list(vector)}],
                       'telemetry': {'inference_ms': 10.0}})

def test_token_is_required(api):
    assert call(api, 'GET', '/devices', token=None)[0] == 401
    assert call(api, 'GET', '/devices', token='wrong')[0] == 401
    assert call(api, 'GET', '/health', token=None)[0] == 200
    assert call(api, 'GET', '/nothing')[0] == 404

def test_register_devices(api):
    status, d = call(api, 'POST', '/devices',
                     {'id': 'A1', 'name': 'north', 'position': [0, 0, 0],
                      'rotation': [0, 0, 90]})
    assert status == 200 and d['name'] == 'north'
    assert np.allclose(np.array(d['pose']).reshape(4, 4),
                       geometry.pose_matrix([0, 0, 0], [0, 0, 90]))
    status, d = call(api, 'POST', '/devices', {'id': 'A1', 'name': 'renamed'})
    assert d['name'] == 'renamed' and d['pose'] is not None
    assert call(api, 'POST', '/devices', {'id': 'A2', 'pose': [2] * 16})[0] == 400
    assert [d['id'] for d in call(api, 'GET', '/devices')[1]] == ['A1']

def test_two_arrays_triangulate_on_the_pump(api):
    # Two arrays looking at the center of the pump, (5, 0, 0).
    call(api, 'POST', '/devices', {'id': 'A1', 'position': [0, -5, 0]})
    call(api, 'POST', '/devices', {'id': 'A2', 'position': [5, 5, 0],
                                   'rotation': [0, 0, -90]})
    t = 1_800_000_000.0
    server.handle_predictions('A1', message('A1', t, [1, 1, 0]))
    server.handle_predictions('A2', message('A2', t + 0.1, [1, 0, 0]))
    status, locations = call(api, 'GET', '/locations')
    assert status == 200
    last = locations[0]
    assert last['method'] == 'triangulation'
    assert last['devices'] == ['A1', 'A2']
    assert np.allclose(last['point'], [5, 0, 0], atol=1e-6)
    assert last['asset']['id'] == 'pump' and last['asset']['distance'] == 0
    # The first message alone was located by ray casting.
    assert locations[1]['method'] == 'raycast'
    assert locations[1]['asset']['id'] == 'pump'

    status, predictions = call(api, 'GET', '/predictions?device=A2')
    assert status == 200 and len(predictions) == 1
    assert predictions[0]['vector'] == [1, 0, 0]
    devices = {d['id']: d for d in call(api, 'GET', '/devices')[1]}
    assert devices['A1']['telemetry'] == {'inference_ms': 10.0}

def test_bad_messages_are_rejected(api):
    with pytest.raises(ValueError):
        server.handle_predictions('A1', message('A2', 0, [1, 0, 0]))
    with pytest.raises(ValueError):
        server.handle_predictions('A1', message('A1', 0, [0, 0, 0]))
    with pytest.raises(ValueError):
        server.handle_predictions('A1', message('A1', 0, [1, 0, 0],
                                                confidence=7))
    assert call(api, 'GET', '/predictions')[1] == []

def test_raycast_and_triangulate_endpoints(api):
    call(api, 'POST', '/devices', {'id': 'A1', 'position': [0, 0, 0]})
    call(api, 'POST', '/devices', {'id': 'A2', 'position': [5, 5, 0]})
    status, r = call(api, 'POST', '/raycast', {'device': 'A1',
                                               'vector': [1, 0, 0]})
    assert status == 200 and [h['id'] for h in r['hits']] == ['pump', 'wall']
    status, r = call(api, 'POST', '/triangulate', {'observations': [
        {'device': 'A1', 'vector': [1, 0, 0]},
        {'device': 'A2', 'vector': [0, -1, 0]}]})
    assert status == 200 and np.allclose(r['point'], [5, 0, 0])
    assert r['asset']['id'] == 'pump'
    status, r = call(api, 'POST', '/triangulate', {'observations': [
        {'device': 'A1', 'vector': [1, 0, 0]},
        {'device': 'NOPE', 'vector': [0, -1, 0]}]})
    assert status == 404

def test_documents_search_and_report(api, monkeypatch):
    status, r = call(api, 'POST', '/documents', {
        'source': 'pump.txt', 'page': 12,
        'text': 'Cavitation in the pump causes a crackling noise. Check the '
                'suction pressure. Contact mario.rossi@example.com.'})
    assert status == 200 and r['chunks'] == 1
    status, found = call(api, 'GET', '/search?q=pump+cavitation')
    assert status == 200 and found[0]['source'] == 'pump.txt'

    prompts = []
    def fake_claude(prompt, model):
        prompts.append(prompt)
        return 'Severity: WARNING. Call mario.rossi@example.com.'
    monkeypatch.setattr(rag, 'ask_claude', fake_claude)
    status, r = call(api, 'POST', '/report', {'class': 'pump_cavitation',
                                              'asset': 'pump'})
    assert status == 200
    assert 'suction pressure' in prompts[0]
    assert r['report'] == 'Severity: WARNING. Call [redacted].'
    assert r['sources'] == [{'source': 'pump.txt', 'page': 12}]
