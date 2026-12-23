import numpy as np

from gpux import conventions as cv
from gpux import math3d as m


def test_quat_rotate_matches_matrix():
    q = m.quat_from_axis_angle([0, 0, 1], np.pi / 2)
    assert np.allclose(m.quat_rotate(q, [1, 0, 0]), [0, 1, 0], atol=1e-6)
    assert np.allclose(m.quat_to_mat3(q) @ np.array([1, 0, 0]), [0, 1, 0], atol=1e-6)


def test_quat_mul_order():
    a = m.quat_from_axis_angle([0, 0, 1], np.pi / 2)
    b = m.quat_from_axis_angle([1, 0, 0], np.pi / 2)
    v = np.array([0, 1, 0], np.float32)
    assert np.allclose(m.quat_rotate(m.quat_mul(a, b), v), m.quat_rotate(a, m.quat_rotate(b, v)), atol=1e-6)


def test_batched_trs():
    n = 5
    t = np.random.rand(n, 3).astype(np.float32)
    q = m.normalize(np.random.rand(n, 4))
    s = np.random.rand(n, 3).astype(np.float32) + 0.5
    M = m.mat4_trs(t, q, s)
    p = np.array([1, 2, 3], np.float32)
    for i in range(n):
        expect = m.quat_rotate(q[i], p * s[i]) + t[i]
        assert np.allclose((M[i] @ np.append(p, 1))[:3], expect, atol=1e-5)


def test_look_at_zup():
    V = m.look_at(eye=[0, -5, 0], target=[0, 0, 0], up=[0, 0, 1])
    # world +Z is view +Y (up), target lies on view -Z
    assert np.allclose(V[:3, :3] @ [0, 0, 1], [0, 1, 0], atol=1e-6)
    assert np.allclose((V @ [0, 0, 0, 1])[:3], [0, 0, -5], atol=1e-6)


def test_perspective_depth_range():
    P = m.perspective(1.0, 1.0, 0.1, 100.0, depth_zero_to_one=True)
    near = P @ [0, 0, -0.1, 1]
    far = P @ [0, 0, -100.0, 1]
    assert np.isclose(near[2] / near[3], 0.0, atol=1e-5)
    assert np.isclose(far[2] / far[3], 1.0, atol=1e-5)


def test_roblox_axes():
    # gpux up (+Z) is Roblox up (+Y); gpux forward (+Y) is Roblox forward (-Z)
    assert np.allclose(cv.to_roblox_vector([0, 0, 1]), [0, 1, 0])
    assert np.allclose(cv.to_roblox_vector([0, 1, 0]), [0, 0, -1])
    assert np.isclose(np.linalg.det(cv.GPUX_TO_ROBLOX), 1.0)


def test_roblox_quat_agrees_with_vectors():
    q = m.normalize(np.random.rand(4))
    v = np.random.rand(3).astype(np.float32)
    lhs = m.quat_rotate(cv.to_roblox_quat(q), cv.to_roblox_vector(v))
    rhs = cv.to_roblox_vector(m.quat_rotate(q, v))
    assert np.allclose(lhs, rhs, atol=1e-5)
