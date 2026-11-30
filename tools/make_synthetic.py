"""Render synthetic depth sequences with exact ground truth.

A torso-like phantom lies on a table, seen by one depth camera from above at an
angle. Each scenario moves the phantom (or the camera) in a known way and writes
a sequence directory:

  setup.json   camera intrinsics, camera pose in the table frame, ROIs, thresholds
  depth.txt    "timestamp depth/NNNNNN.png" (16-bit PNG, depth_scale metres/unit)
  gt.txt       "timestamp tx ty tz qx qy qz qw breath_mm": true object displacement
               in the table frame (x lateral, y longitudinal, z up), metres
"""
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

FPS = 30
W, H, F = 640, 480, 570.0
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])
DEPTH_SCALE = 0.0002  # metres per unit, same as TUM (factor 5000)
ISO = np.array([0.0, 0.0, 0.10])
CAM_POS = np.array([-0.70, -0.25, 1.00])
rng = np.random.default_rng(7)


def look_at(pos, target):
    """Camera pose in the table frame (x right, y down, z forward in the image)."""
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = pos
    return T


def mesh(vertices, triangles):
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(np.asarray(vertices, np.float32))
    m.triangle.indices = o3d.core.Tensor(np.asarray(triangles, np.int32))
    return m


def tube(radius_a, radius_b, y0, y1, ny=70, nu=72):
    """Closed tube along y with elliptic cross-section, bottom resting on z=0.
    Returns vertices, triangles, outward normals and the angle u of each vertex."""
    ys = np.linspace(y0, y1, ny)
    us = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    yy, uu = np.meshgrid(ys, us, indexing="ij")
    a, b = radius_a(yy), radius_b(yy)
    v = np.stack([a * np.cos(uu), yy, b + b * np.sin(uu)], -1).reshape(-1, 3)
    n = np.stack([np.cos(uu) / a, np.zeros_like(uu), np.sin(uu) / b], -1).reshape(-1, 3)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    tris = []
    for i in range(ny - 1):
        for j in range(nu):
            p, q = i * nu + j, i * nu + (j + 1) % nu
            tris += [[p, q, p + nu], [q, q + nu, p + nu]]
    # end caps
    for end, i in ((len(v), 0), (len(v) + 1, ny - 1)):
        for j in range(nu):
            tris.append([end, i * nu + j, i * nu + (j + 1) % nu])
    caps = np.array([[0, y0, radius_b(y0)], [0, y1, radius_b(y1)]])
    v = np.vstack([v, caps])
    n = np.vstack([n, [[0, -1, 0], [0, 1, 0]]])
    u = np.concatenate([uu.ravel(), [0, 0]])
    return v, np.array(tris), n, u


def torso():
    s = lambda y: y / 0.27
    a = lambda y: 0.15 + 0.025 * np.exp(-((s(y) - 0.35) / 0.3) ** 2) - 0.02 * np.exp(-((s(y) + 0.4) / 0.25) ** 2)
    b = lambda y: 0.09 + 0.02 * np.exp(-((s(y) - 0.3) / 0.35) ** 2)
    v, t, n, u = tube(a, b, -0.27, 0.27)
    # breathing moves the chest/abdomen top along its normal (weight 0..1)
    w = np.exp(-((v[:, 1] - 0.03) / 0.08) ** 2) * np.clip(np.sin(u), 0, None) ** 4
    w[-2:] = 0
    return v, t, n, w


def cylinder():
    r = lambda y: np.full_like(np.asarray(y, float), 0.09)
    v, t, n, _ = tube(r, r, -0.60, 0.31)
    return v, t, n, np.zeros(len(v))


def box(lo, hi, yaw_deg=0.0):
    m = o3d.geometry.TriangleMesh.create_box(*(np.array(hi) - np.array(lo)))
    m.translate(lo)
    if yaw_deg:
        m.rotate(Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix(), center=m.get_center())
    return mesh(np.asarray(m.vertices), np.asarray(m.triangles))


STATIC = [
    box([-0.6, -0.8, -0.05], [0.6, 0.8, 0.0]),       # table, top at z = 0
    box([-0.22, 0.36, 0.0], [-0.06, 0.50, 0.12]),    # two fixed blocks at the head end
    box([0.06, 0.38, 0.0], [0.24, 0.52, 0.20], 25),  # (used to detect a moved camera)
]


def render(obj_vertices, obj_tris, T_table_cam, extra=()):
    scene = o3d.t.geometry.RaycastingScene()
    for m in STATIC + [mesh(obj_vertices, obj_tris)] + list(extra):
        scene.add_triangles(m)
    extr = np.linalg.inv(T_table_cam)
    rays = scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(extr), W, H)
    hit = scene.cast_rays(rays)
    r = rays.numpy()
    t = hit["t_hit"].numpy()
    nrm = hit["primitive_normals"].numpy()
    d = r[..., 3:] / np.linalg.norm(r[..., 3:], axis=-1, keepdims=True)
    p = r[..., :3] + r[..., 3:] * t[..., None]
    z = (np.c_[p.reshape(-1, 3), np.ones(W * H)] @ extr.T)[:, 2].reshape(H, W)
    cos = np.abs((nrm * d).sum(-1))
    valid = np.isfinite(t) & (cos > 0.15)
    z = np.where(valid, z, 0.0)
    z = z + rng.normal(0, 1, z.shape) * 0.0015 * z ** 2   # stereo-like noise, ~2 mm at 1.2 m
    valid &= rng.random(z.shape) > 0.01                    # random dropouts
    out = np.where(valid, np.round(z / DEPTH_SCALE), 0)
    return np.clip(out, 0, 65535).astype(np.uint16)


def write(name, n_frames, motion, shape=torso, cam_motion=None, breath_roi=True, extra=lambda ts: ()):
    """motion(t) -> (translation m, rotvec rad, breath_mm) of the object about ISO."""
    out = Path("data/synthetic") / name
    (out / "depth").mkdir(parents=True, exist_ok=True)
    v0, tris, n0, w = shape()
    T_cam = look_at(CAM_POS, ISO)
    setup = {
        "fx": F, "fy": F, "cx": K[0, 2], "cy": K[1, 2], "width": W, "height": H,
        "depth_scale": DEPTH_SCALE, "T_table_cam": T_cam.tolist(), "isocenter": ISO.tolist(),
        "roi_min": [-0.26, -0.28, 0.015], "roi_max": [0.26, 0.28, 0.40],
        "bg_roi_min": [-0.5, 0.33, -0.01], "bg_roi_max": [0.5, 0.65, 0.40],
    }
    if breath_roi:
        setup |= {"breath_roi_min": [-0.15, -0.14, 0.12], "breath_roi_max": [0.15, 0.20, 0.40]}
    (out / "setup.json").write_text(json.dumps(setup, indent=1))
    depth_lines, gt_lines = [], []
    for i in range(n_frames):
        ts = i / FPS
        t, rv, breath = motion(ts)
        R = Rotation.from_rotvec(rv).as_matrix()
        v = v0 + n0 * (w[:, None] * breath / 1000.0)
        v = (v - ISO) @ R.T + ISO + t
        T = T_cam if cam_motion is None else cam_motion(ts) @ T_cam
        iio.imwrite(out / f"depth/{i:06d}.png", render(v, tris, T, extra(ts)))
        M_t = t + ISO - R @ ISO  # displacement as a transform about the table origin
        q = Rotation.from_matrix(R).as_quat()
        depth_lines.append(f"{ts:.6f} depth/{i:06d}.png")
        gt_lines.append(f"{ts:.6f} " + " ".join(f"{x:.9f}" for x in [*M_t, *q]) + f" {breath:.4f}")
    (out / "depth.txt").write_text("\n".join(depth_lines) + "\n")
    (out / "gt.txt").write_text("\n".join(gt_lines) + "\n")
    print(f"{name}: {n_frames} frames")


ZERO = (np.zeros(3), np.zeros(3), 0.0)


def occluder(ts):
    """A 12 x 14 cm plate held 6 cm above the abdomen from 3 s to 7 s (hides ~20% of the ROI)."""
    return [box([-0.10, -0.24, 0.26], [0.04, -0.10, 0.27])] if 3.0 <= ts < 7.0 else []


def occlusion_motion(ts):
    """Phantom shifts 1.5 mm laterally at 5 s, while the plate is in view."""
    return (np.array([1.5e-3, 0, 0]) if ts >= 5.0 else np.zeros(3)), np.zeros(3), 0.0


def steps(ts):
    """Known offsets held for 0.5 s each after 1 s at rest: translations, then rotations."""
    poses = [ZERO]
    for ax in range(3):
        for mm in (0.5, 1, 2, 5, 10):
            t = np.zeros(3); t[ax] = mm / 1000
            poses.append((t, np.zeros(3), 0.0))
    for ax in range(3):
        for deg in (0.5, 1, 2, 5):
            r = np.zeros(3); r[ax] = np.radians(deg)
            poses.append((np.zeros(3), r, 0.0))
    i = 0 if ts < 1.0 else 1 + int((ts - 1.0) / 0.5)
    return poses[min(i, len(poses) - 1)]


def drift(ts):
    """At rest for 1 s, then drifts 1 mm/s + 0.2 deg/s; corrected back to zero at 8 s."""
    if ts < 1.0 or ts >= 8.0:
        return ZERO
    k = ts - 1.0
    return np.array([1e-3, 0.3e-3, -0.2e-3]) * k, np.array([0, 0, np.radians(0.2)]) * k, 0.0


def breathing(ts):
    """Breathing at 0.25 Hz (0-6 mm chest rise) with a 2 mm lateral shift at 10 s."""
    b = 0.0 if ts < 1.0 else 6.0 * np.sin(np.pi * 0.25 * (ts - 1.0)) ** 2
    t = np.array([2e-3, 0, 0]) if ts >= 10.0 else np.zeros(3)
    return t, np.zeros(3), b


def bump(ts):
    """Camera knocked at 5 s: 3 mm and 0.5 deg. The phantom itself does not move."""
    T = np.eye(4)
    if ts >= 5.0:
        T[:3, :3] = Rotation.from_rotvec(np.radians(0.5) * np.array([0.6, 0, 0.8])).as_matrix()
        T[:3, 3] = [0.002, -0.002, 0.001]
        T[:3, 3] += CAM_POS - T[:3, :3] @ CAM_POS  # rotate about the camera centre
    return T


def roll(ts):
    """Cylinder rolls about its own axis and slides along it: unobservable motion."""
    if ts < 1.0:
        return ZERO
    k = min(ts - 1.0, 4.0)
    rv = np.array([0, np.radians(1.0) * k, 0])
    # rotation about the cylinder axis (x = 0, z = 0.09), expressed about ISO
    R = Rotation.from_rotvec(rv).as_matrix()
    axis_pt = np.array([0, 0, 0.09])
    t = (axis_pt - ISO) - R @ (axis_pt - ISO) + np.array([0, 1.5e-3 * k, 0])
    return t, rv, 0.0


if __name__ == "__main__":
    which = set(sys.argv[1:]) or {"static", "steps", "drift", "breathing", "bump", "cylinder", "occlusion"}
    jobs = {
        "static": lambda: write("static", 300, lambda ts: ZERO),
        "steps": lambda: write("steps", 30 + 27 * 15, steps),
        "drift": lambda: write("drift", 300, drift),
        "breathing": lambda: write("breathing", 600, breathing),
        "bump": lambda: write("bump", 300, lambda ts: ZERO, cam_motion=bump),
        "cylinder": lambda: write("cylinder", 180, roll, shape=cylinder, breath_roi=False),
        "occlusion": lambda: write("occlusion", 300, occlusion_motion, extra=occluder),
    }
    for k in jobs:
        if k in which:
            jobs[k]()
