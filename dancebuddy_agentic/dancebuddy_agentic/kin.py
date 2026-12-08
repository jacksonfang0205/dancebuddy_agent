"""Rotation helpers that transfer code may import (`import kin`). Pure math; nothing about any character.

Frames
  scene / world : metres, +Z up; the dance camera is on -Y looking toward +Y, so +X is image right.
  MediaPipe world landmarks: x image right, y down, z away from the camera -> mp_to_world gives (x, z, -y).
  bone rest frame: columns of rig["bones"][b]["rest_rotation"] (local X, Y, Z in world; Y runs head -> tail).

A "delta" is a world-space rotation (3x3) applied to a bone relative to its rest orientation: posed_world_rotation =
delta @ rest_rotation. A child bone inherits its parent's delta unless you give it its own. Blender stores the pose as
a quaternion in the bone's rest frame relative to the parent; local_quat converts:
    L = R_b^T @ D_parent^T @ D_b @ R_b
All functions accept a leading frame axis: (n, 3, 3) matrices, (n, 4) quaternions [w, x, y, z], (n, 3) vectors.
"""

import numpy as np


def mp_to_world(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def normalize(v, eps=1e-9):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def quat_to_mat(q):
    q = normalize(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_to_quat(m):
    m = np.asarray(m, float)
    shp = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = normalize(q)
    return q.reshape(shp + (4,))


def quat_mul(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_conj(q):
    q = np.asarray(q, float)
    return q * np.array([1, -1, -1, -1])


def axis_angle(axis, angle):
    """Rotation matrices about axis (3,) or (n, 3) by angle (radians, scalar or (n,))."""
    axis = normalize(axis)
    angle = np.asarray(angle, float)
    h = angle[..., None] / 2
    q = np.concatenate([np.cos(h), np.sin(h) * axis], -1)
    return quat_to_mat(q)


def rotation_between(a, b):
    """Smallest rotation (3x3) taking direction a to direction b."""
    a, b = np.broadcast_arrays(normalize(a), normalize(b))
    c = np.cross(a, b)
    d = np.sum(a * b, -1)
    q = np.concatenate([(1 + d)[..., None], c], -1)
    bad = (1 + d) < 1e-6  # opposite directions: turn half a turn about any perpendicular axis
    if np.any(bad):
        perp = np.cross(a[bad], np.array([1.0, 0, 0]))
        weak = np.linalg.norm(perp, axis=-1) < 1e-6
        perp[weak] = np.cross(a[bad][weak], np.array([0, 1.0, 0]))
        q[bad] = np.concatenate([np.zeros((bad.sum(), 1)), normalize(perp)], -1)
    return quat_to_mat(q)


def rest(rig, bone):
    return np.asarray(rig["bones"][bone]["rest_rotation"], float)


def rest_axis(rig, bone):
    """Unit vector head -> tail of the bone at rest (world)."""
    return rest(rig, bone)[:, 1]


def local_quat(rig, bone, delta, parent_delta=None):
    """Blender pose quaternion for `bone` so that its world rotation is delta @ rest, given the parent's delta
    (identity if None)."""
    R = rest(rig, bone)
    D = np.asarray(delta, float)
    Dp = np.eye(3) if parent_delta is None else np.asarray(parent_delta, float)
    L = R.T @ np.swapaxes(Dp, -1, -2) @ D @ R
    q = mat_to_quat(L)
    return make_continuous(q) if q.ndim == 2 else q


def local_offset(rig, bone, offset_world, parent_delta=None):
    """Pose location for `bone` that moves its head by offset_world (metres, world), given the parent's delta."""
    R = rest(rig, bone)
    v = np.asarray(offset_world, float)
    if parent_delta is not None:
        v = np.einsum("...ji,...j->...i", np.asarray(parent_delta, float), v)
    s = float(np.mean(rig.get("armature_scale", [1, 1, 1])))
    return (v @ R) / s


def aim(rig, bone, direction, parent_delta=None, twist=None):
    """Delta that turns the bone's rest axis to point along `direction` (world), with an optional extra twist
    (radians) about the new direction. Returns (delta, local quaternion)."""
    D = rotation_between(rest_axis(rig, bone), direction)
    if twist is not None:
        D = axis_angle(normalize(direction), twist) @ D
    return D, local_quat(rig, bone, D, parent_delta)


def make_continuous(q):
    """Flip quaternion signs so consecutive frames agree (q and -q are the same rotation)."""
    q = np.array(q, float)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def slerp(q0, q1, t):
    q0, q1 = normalize(q0), normalize(q1)
    d = np.sum(q0 * q1, -1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.abs(d)
    th = np.arccos(np.clip(d, -1, 1))
    s = np.sin(th)
    t = np.asarray(t, float)[..., None] if np.ndim(t) else t
    w0 = np.where(s < 1e-6, 1 - t, np.sin((1 - t) * th) / np.where(s < 1e-6, 1, s))
    w1 = np.where(s < 1e-6, t, np.sin(t * th) / np.where(s < 1e-6, 1, s))
    return normalize(w0 * q0 + w1 * q1)


def angle_of(m):
    """Rotation angle (radians) of rotation matrices."""
    return np.arccos(np.clip((np.trace(m, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
