"""Turn the downloaded public datasets into what the C++ tools read.

  tum      data/seq/tum_<name>/{setup.json, depth.txt, gt.txt}  (images stay in data/tum)
  tless    data/tless/model_points/obj_NNNNNN.bin  (CAD surface samples + outward normals, metres)
  tless_v2 data/tless_v2/bop/<sensor>_01/  (original T-LESS scene 01 converted to BOP layout)
  spygrt   data/seq/spygrt_cam<k>/  (RealSense .bag recordings -> 16-bit PNG sequence)

Usage: python tools/prepare_data.py [tum] [tless] [tless_v2] [spygrt]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

DATA = Path("data")

TUM_K = {  # colour camera intrinsics from the TUM RGB-D page; depth is pre-registered to colour
    "freiburg1": (517.3, 516.5, 318.6, 255.3),
    "freiburg2": (520.9, 521.0, 325.1, 249.7),
    "freiburg3": (535.4, 539.2, 320.1, 247.6),
}


def read_tum_list(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith("#"):
            rows.append(line.split())
    return rows


def to_T(t, q):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q).as_matrix()
    T[:3, 3] = t
    return T


def tum():
    for src in sorted((DATA / "tum").glob("rgbd_dataset_*")):
        name = src.name.replace("rgbd_dataset_", "")
        gt = np.array(read_tum_list(src / "groundtruth.txt"), float)
        slerp = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))
        frames = []
        for ts, path in read_tum_list(src / "depth.txt"):
            t = float(ts)
            k = np.searchsorted(gt[:, 0], t)
            if k == 0 or k >= len(gt) or gt[k, 0] - gt[k - 1, 0] > 0.05:
                continue  # no motion-capture pose around this frame
            a = (t - gt[k - 1, 0]) / (gt[k, 0] - gt[k - 1, 0])
            pos = (1 - a) * gt[k - 1, 1:4] + a * gt[k, 1:4]
            frames.append((ts, path, to_T(pos, slerp([t])[0].as_quat())))
        out = DATA / "seq" / f"tum_{name}"
        out.mkdir(parents=True, exist_ok=True)
        fx, fy, cx, cy = TUM_K[name.split("_")[0]]
        setup = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "depth_scale": 1 / 5000,
                 "max_depth": 3.0, "voxel": 0.01, "ref_voxel": 0.005, "ref_frames": 1}
        (out / "setup.json").write_text(json.dumps(setup, indent=1))
        # The camera moves around a static scene. Seen from the camera, the scene moved by
        # M_i = inv(P_i) @ P_0, which is what the monitor estimates (table frame = first camera frame).
        P0 = frames[0][2]
        dl, gl = [], []
        for ts, path, P in frames:
            M = np.linalg.inv(P) @ P0
            q = Rotation.from_matrix(M[:3, :3]).as_quat()
            dl.append(f"{ts} ../../tum/{src.name}/{path}")
            gl.append(f"{ts} " + " ".join(f"{x:.9f}" for x in [*M[:3, 3], *q]) + " nan")
        (out / "depth.txt").write_text("\n".join(dl) + "\n")
        (out / "gt.txt").write_text("\n".join(gl) + "\n")
        print(f"{out}: {len(frames)} frames with ground truth")


def tless():
    import open3d as o3d
    out = DATA / "tless" / "model_points"
    out.mkdir(parents=True, exist_ok=True)
    for ply in sorted((DATA / "tless" / "models_cad").glob("obj_*.ply")):
        mesh = o3d.io.read_triangle_mesh(str(ply))
        mesh.scale(0.001, center=(0, 0, 0))  # mm -> m
        mesh.compute_triangle_normals()
        n_pts = int(mesh.get_surface_area() / (0.0015 ** 2))  # one sample per ~1.5 mm
        pc = mesh.sample_points_uniformly(n_pts, use_triangle_normal=True)
        p, n = np.asarray(pc.points), np.asarray(pc.normals)
        if np.mean(np.sum((p - p.mean(0)) * n, 1)) < 0:  # make normals point outwards
            n = -n
        np.hstack([p, n]).astype(np.float32).tofile(out / f"{ply.stem}.bin")
    print(f"{out}: {len(list(out.glob('*.bin')))} models")


if __name__ == "__main__":
    steps = sys.argv[1:] or ["tum", "tless", "tless_v2", "spygrt"]
    for s in steps:
        globals()[s]()
