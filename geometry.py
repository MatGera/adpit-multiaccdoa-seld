# geometry.py -- From directions of arrival to places in the building.
#
# Each microphone array reports directions in its own frame of reference.
# A pose, the 4x4 matrix [R | t] measured when the array is installed,
# takes them to the building frame:
#
#   origin    = t           where the array is
#   direction = R @ v       where it is listening, in building coordinates
#
# With one array we know a half line, and the best we can do is to walk
# along it until it hits something in the building model: raycast().
# With two or more arrays hearing the same class at the same time we can
# intersect the half lines: triangulate().
#
# The building model is just a soup of triangles, each owned by an asset
# (a pump, a valve, a wall), loaded from IFC or OBJ. Ray casting tests the
# ray against all the triangles at once with numpy. There is no spatial
# index: a model with a million triangles takes a few tens of milliseconds
# per ray, which is fine for this job, and a BVH can be added the day it
# is not.
#
# This file also has the 2D version of the same idea for cameras: a
# homography maps pixels on the floor to floor coordinates.
#
# See LICENSE for copyright and license information.

import numpy as np

# -----------------------------------------------------------------------------
# Poses and rays
# -----------------------------------------------------------------------------

# Build a pose from a position in meters and (roll, pitch, yaw) in degrees,
# applied in this order: first roll around x, then pitch around y, then
# yaw around z, so R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
def pose_matrix(position, rotation=(0, 0, 0)):
    roll, pitch, yaw = np.radians(rotation)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    pose = np.eye(4)
    pose[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                    [-sp,     cp * sr,                cp * cr]]
    pose[:3, 3] = position
    return pose

# The ray, in building coordinates, of a direction 'vector' heard by an
# array with the given pose. Returns (origin, unit direction).
def ray(pose, vector):
    pose = np.asarray(pose, dtype=np.float64)
    d = pose[:3, :3] @ np.asarray(vector, dtype=np.float64)
    return pose[:3, 3].copy(), d / np.linalg.norm(d)

# -----------------------------------------------------------------------------
# Triangulation
# -----------------------------------------------------------------------------

# The point closest to a set of rays, in the least squares sense.
#
# The squared distance of a point p from the line through o with unit
# direction d is |(I - d d^T)(p - o)|^2: (I - d d^T) removes the component
# along the line. Summing over the rays (with weights) and setting the
# gradient to zero gives a 3x3 linear system:
#
#   sum_i w_i (I - d_i d_i^T) p = sum_i w_i (I - d_i d_i^T) o_i
#
# No iterations, no initial guess, no scipy. The system is singular only
# when the rays are all parallel, and then there is no answer to find.
#
# Returns (point, residual) where the residual is the RMS distance in
# meters between the point and the rays: a few centimeters means the
# arrays agree, meters mean they are probably hearing different sources.
# Returns None if the rays are (nearly) parallel or if the point is
# behind one of the arrays: rays are half lines, and a solution behind a
# microphone is a solution of the equations, not of the problem.
def triangulate(origins, directions, weights=None):
    origins = np.asarray(origins, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    if weights is None:
        weights = np.ones(len(origins))
    A = np.zeros((3, 3))
    b = np.zeros(3)
    projections = []
    for o, d, w in zip(origins, directions, weights):
        P = np.eye(3) - np.outer(d, d)
        projections.append(P)
        A += w * P
        b += w * P @ o
    if len(origins) < 2 or np.linalg.cond(A) > 1e8:
        return None
    point = np.linalg.solve(A, b)
    if any(np.dot(point - o, d) <= 0 for o, d in zip(origins, directions)):
        return None
    distances = [np.linalg.norm(P @ (point - o))
                 for P, o in zip(projections, origins)]
    return point, float(np.sqrt(np.mean(np.square(distances))))

# -----------------------------------------------------------------------------
# Building models
# -----------------------------------------------------------------------------

# A mesh is a plain dict:
#
#   triangles   (N, 3, 3) float64, the vertices of every triangle
#   owner       (N,) int, index into 'assets' of the asset of every triangle
#   assets      list of {'id', 'name', 'type'} dicts
#   boxes       (len(assets), 2, 3): the bounding box of every asset
def make_mesh(triangles, owner, assets):
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    owner = np.asarray(owner, dtype=np.int64)
    boxes = np.zeros((len(assets), 2, 3))
    for i in range(len(assets)):
        points = triangles[owner == i].reshape(-1, 3)
        if len(points):
            boxes[i] = points.min(axis=0), points.max(axis=0)
        else:
            boxes[i] = np.inf, -np.inf      # No geometry: never the nearest.
    return {'triangles': triangles, 'owner': owner, 'assets': assets,
            'boxes': boxes}

# Load a Wavefront OBJ file. Every 'o' or 'g' line starts a new asset named
# after it; faces with more than three vertices are split into a fan of
# triangles. OBJ is here because any 3D tool can write it, which makes it
# the easy way to test without a BIM model.
def load_obj(path):
    vertices, triangles, owner, assets = [], [], [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'v':
                vertices.append([float(x) for x in parts[1:4]])
            elif parts[0] in ('o', 'g'):
                name = ' '.join(parts[1:]) or 'unnamed'
                assets.append({'id': name, 'name': name, 'type': 'obj'})
            elif parts[0] == 'f':
                if not assets:
                    assets.append({'id': 'default', 'name': 'default',
                                   'type': 'obj'})
                index = [int(p.split('/')[0]) for p in parts[1:]]
                index = [i - 1 if i > 0 else len(vertices) + i for i in index]
                for k in range(1, len(index) - 1):
                    triangles.append([vertices[index[0]], vertices[index[k]],
                                      vertices[index[k + 1]]])
                    owner.append(len(assets) - 1)
    return make_mesh(triangles, owner, assets)

# Load an IFC file with IfcOpenShell: every IfcProduct with geometry
# becomes an asset, identified by its GlobalId.
def load_ifc(path):
    import ifcopenshell
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    # IfcOpenShell 0.7 names settings with constants, 0.8 with strings.
    settings.set(getattr(settings, 'USE_WORLD_COORDS', 'use-world-coords'),
                 True)
    triangles, owner, assets = [], [], []
    for product in ifcopenshell.open(path).by_type('IfcProduct'):
        if not product.Representation:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, product)
        except RuntimeError:
            continue
        verts = np.array(shape.geometry.verts).reshape(-1, 3)
        faces = np.array(shape.geometry.faces).reshape(-1, 3)
        if len(faces) == 0:
            continue
        assets.append({'id': product.GlobalId,
                       'name': product.Name or product.is_a(),
                       'type': product.is_a()})
        triangles.append(verts[faces])
        owner += [len(assets) - 1] * len(faces)
    if not triangles:
        return make_mesh(np.zeros((0, 3, 3)), [], [])
    return make_mesh(np.concatenate(triangles), owner, assets)

def load_mesh(path):
    return load_ifc(path) if path.lower().endswith('.ifc') else load_obj(path)

# -----------------------------------------------------------------------------
# Ray casting
# -----------------------------------------------------------------------------

# Cast a ray from 'origin' along 'direction' and return the assets it hits
# within 'max_distance' meters, nearest first, as a list of dicts with the
# asset, the distance and the hit point. An asset is reported once, at its
# first hit: a ray going through a pump enters and exits it, and the exit
# is not interesting.
#
# The intersection test is Moller-Trumbore, written with numpy so that it
# runs on all the triangles at once. For each triangle (v0, v1, v2) it
# solves origin + t*d = v0 + u*(v1-v0) + v*(v2-v0) with Cramer's rule; the
# ray hits if u >= 0, v >= 0, u + v <= 1 and t > 0.
def raycast(mesh, origin, direction, max_distance=200.0):
    tri = mesh['triangles']
    if len(tri) == 0:
        return []
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    p = np.cross(d, e2)
    det = np.einsum('ij,ij->i', e1, p)
    valid = np.abs(det) > 1e-12             # Ray parallel to the triangle.
    inv = 1.0 / np.where(valid, det, 1.0)
    s = o - tri[:, 0]
    u = np.einsum('ij,ij->i', s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum('ij,ij->i', e2, q) * inv
    hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & \
          (t <= max_distance)

    hits, seen = [], set()
    for i in np.nonzero(hit)[0][np.argsort(t[hit])]:
        asset = int(mesh['owner'][i])
        if asset in seen:
            continue
        seen.add(asset)
        hits.append(dict(mesh['assets'][asset], distance=float(t[i]),
                         point=(o + t[i] * d).tolist()))
    return hits

# The asset nearest to 'point', measuring the distance from the bounding
# boxes (zero if the point is inside one). Boxes are a rough shape, but
# what we want to know is "what is over there", and for that they are
# good enough. Returns (asset dict, distance) or (None, None).
def nearest_asset(mesh, point):
    if not mesh['assets']:
        return None, None
    lo, hi = mesh['boxes'][:, 0], mesh['boxes'][:, 1]
    outside = np.maximum(np.maximum(lo - point, point - hi), 0)
    distance = np.linalg.norm(outside, axis=1)
    i = int(np.argmin(distance))
    return mesh['assets'][i], float(distance[i])

# -----------------------------------------------------------------------------
# Homographies
# -----------------------------------------------------------------------------

# Similarity transform moving 'points' (N, 2) to the origin with a mean
# distance of sqrt(2), the normalization that keeps the DLT numerically
# sane when pixel coordinates are in the thousands (Hartley).
def _normalizer(points):
    c = points.mean(axis=0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(points - c, axis=1))
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

# The 3x3 homography taking 'pixels' (N, 2) to 'world' (N, 2) floor
# coordinates, from at least four correspondences, with the Direct Linear
# Transform: every pair gives two linear equations in the nine entries of
# H, and the least squares solution is the last right singular vector.
def homography(pixels, world):
    pixels = np.asarray(pixels, dtype=np.float64)
    world = np.asarray(world, dtype=np.float64)
    assert len(pixels) >= 4 and pixels.shape == world.shape
    Tp, Tw = _normalizer(pixels), _normalizer(world)
    rows = []
    for (u, v), (x, y) in zip(pixels @ Tp[:2, :2].T + Tp[:2, 2],
                              world @ Tw[:2, :2].T + Tw[:2, 2]):
        rows.append([-u, -v, -1, 0, 0, 0, u * x, v * x, x])
        rows.append([0, 0, 0, -u, -v, -1, u * y, v * y, y])
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Tw) @ H @ Tp
    return H / H[2, 2]

# Map a pixel to floor coordinates. Returns None for pixels on the horizon
# line, which have no place on the floor.
def apply_homography(H, u, v):
    x, y, w = np.asarray(H) @ np.array([u, v, 1.0])
    if abs(w) < 1e-12:
        return None
    return float(x / w), float(y / w)
