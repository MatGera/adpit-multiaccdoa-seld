# Tests for geometry.py.

import os
import tempfile

import numpy as np

import geometry

CUBE_AND_WALL = '''\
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
o wall
v 10 -5 -5
v 10 5 -5
v 10 5 5
v 10 -5 5
f 9 10 11 12
'''

def mesh():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'b.obj')
        with open(path, 'w') as f:
            f.write(CUBE_AND_WALL)
        return geometry.load_obj(path)

def test_triangulation_is_exact_for_exact_rays():
    target = np.array([5.0, 3.0, 1.0])
    origins = np.array([[0, 0, 0], [10, 0, 0], [5, 10, 2]], dtype=float)
    point, residual = geometry.triangulate(origins, target - origins)
    assert np.allclose(point, target)
    assert residual < 1e-9

def test_triangulation_residual_measures_disagreement():
    origins = [[0, 0, 0], [10, 0, 0]]
    directions = [[1, 1, 0], [-1, 1, 0.2]]           # They don't meet.
    point, residual = geometry.triangulate(origins, directions)
    assert residual > 0.1

def test_no_triangulation_for_parallel_or_backward_rays():
    assert geometry.triangulate([[0, 0, 0], [0, 1, 0]],
                                [[1, 0, 0], [1, 0, 0]]) is None
    assert geometry.triangulate([[0, 0, 0], [10, 0, 0]],
                                [[-1, 0.1, 0], [1, 0.1, 0]]) is None

def test_pose_rotates_and_translates():
    pose = geometry.pose_matrix([1, 2, 3], [0, 0, 90])
    origin, direction = geometry.ray(pose, [1, 0, 0])
    assert np.allclose(origin, [1, 2, 3])
    assert np.allclose(direction, [0, 1, 0])
    pose = geometry.pose_matrix([0, 0, 0], [0, -90, 0])  # Pitch: x to z.
    assert np.allclose(geometry.ray(pose, [1, 0, 0])[1], [0, 0, 1])

def test_raycast_reports_each_asset_once_nearest_first():
    m = mesh()
    assert [a['id'] for a in m['assets']] == ['pump', 'wall']
    hits = geometry.raycast(m, [0, 0, 0], [1, 0, 0])
    assert [h['id'] for h in hits] == ['pump', 'wall']
    assert abs(hits[0]['distance'] - 4) < 1e-9
    assert np.allclose(hits[0]['point'], [4, 0, 0])
    assert geometry.raycast(m, [0, 0, 0], [-1, 0, 0]) == []
    assert geometry.raycast(m, [0, 0, 0], [1, 0, 0], max_distance=3) == []

def test_nearest_asset():
    asset, distance = geometry.nearest_asset(mesh(), np.array([5, 0, 3.0]))
    assert asset['id'] == 'pump' and abs(distance - 2) < 1e-9
    asset, distance = geometry.nearest_asset(mesh(), np.array([5, 0, 0.0]))
    assert asset['id'] == 'pump' and distance == 0

def test_homography_from_points():
    H = np.array([[0.02, 0.001, -3], [0.0005, 0.03, -5], [1e-5, 2e-4, 1]])
    pixels = [[100, 200], [1800, 150], [1700, 1000], [200, 1050], [960, 540]]
    world = [geometry.apply_homography(H, u, v) for u, v in pixels]
    assert np.allclose(geometry.homography(pixels, world), H, atol=1e-9)
