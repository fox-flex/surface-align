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

# Depth images are pre-registered to colour by the OpenNI driver; TUM's own example code
# deprojects them with the ROS default intrinsics, so we do the same.
TUM_K = (525.0, 525.0, 319.5, 239.5)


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
        gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]  # fr2/xyz repeats some timestamps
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
        fx, fy, cx, cy = TUM_K
        setup = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "depth_scale": 1 / 5000,
                 "max_depth": 3.0, "voxel": 0.01, "ref_voxel": 0.005, "ref_frames": 1,
                 # hand-held Kinect v1 at 1-3 m: larger motion between frames and more noise
                 "icp_gates": [0.1, 0.05, 0.02, 0.01], "min_inliers": 0.3, "max_rmse_mm": 15}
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


def tless_v2(step=10):
    """Original T-LESS scene 01 from both sensors -> BOP layout, every 10th image.
    The original release has no visibility masks, so they are rendered here from the CAD
    models at the ground-truth poses (pixel visible = front-most model surface within 15 mm
    of the measured depth), the same idea BOP uses."""
    import shutil
    import imageio.v3 as iio
    import open3d as o3d
    import yaml
    meshes = {}
    for sensor in ("primesense", "kinect"):
        src = DATA / "tless_v2" / f"{sensor}_01"
        if not src.exists():
            print(f"missing {src}")
            continue
        out = DATA / "tless_v2" / "bop" / f"{sensor}_01"
        (out / "depth").mkdir(parents=True, exist_ok=True)
        (out / "mask_visib").mkdir(exist_ok=True)
        load = lambda p: yaml.load(open(p), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        gt, info = load(src / "gt.yml"), load(src / "info.yml")
        cam, gts, infos = {}, {}, {}
        for im in sorted(gt)[::step]:
            K = np.array(info[im]["cam_K"]).reshape(3, 3)
            ds = info[im]["depth_scale"]
            depth = iio.imread(src / "depth" / f"{im:04d}.png")
            H, W = depth.shape
            insts, alone = [], []
            scene = o3d.t.geometry.RaycastingScene()
            for g in gt[im]:
                oid = g["obj_id"]
                if oid not in meshes:
                    meshes[oid] = o3d.io.read_triangle_mesh(str(DATA / "tless" / "models_cad" / f"obj_{oid:06d}.ply"))
                T = np.eye(4)
                T[:3, :3] = np.reshape(g["cam_R_m2c"], (3, 3))
                T[:3, 3] = g["cam_t_m2c"]
                m = o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(meshes[oid]).transform(T))
                insts.append(scene.add_triangles(m))
                alone.append(m)
            rays = scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(np.eye(4)), W, H)
            hit = scene.cast_rays(rays)
            z = hit["t_hit"].numpy() * rays.numpy()[..., 5]  # mm
            gid = hit["geometry_ids"].numpy()
            meas = depth * ds
            gts[str(im)], infos[str(im)] = [], []
            for j, (g, gi) in enumerate(zip(gt[im], insts)):
                vis = (gid == gi) & np.isfinite(z) & (meas > 0) & (np.abs(meas - z) < 15)
                s1 = o3d.t.geometry.RaycastingScene()
                s1.add_triangles(alone[j])
                n_all = np.isfinite(s1.cast_rays(rays)["t_hit"].numpy()).sum()
                iio.imwrite(out / "mask_visib" / f"{im:06d}_{j:06d}.png", (vis * 255).astype(np.uint8))
                gts[str(im)].append({k: g[k] for k in ("cam_R_m2c", "cam_t_m2c", "obj_id")})
                infos[str(im)].append({"visib_fract": float(vis.sum() / max(1, n_all))})
            shutil.copy(src / "depth" / f"{im:04d}.png", out / "depth" / f"{im:06d}.png")
            cam[str(im)] = {"cam_K": K.ravel().tolist(), "depth_scale": ds}
        for name, obj in (("scene_camera", cam), ("scene_gt", gts), ("scene_gt_info", infos)):
            (out / f"{name}.json").write_text(json.dumps(obj))
        print(f"{out}: {len(cam)} images, depth {W}x{H}")


SPYGRT_CAL = {1: "123122061763_cal.txt", 2: "121622060739_cal.txt"}  # serial numbers read from the bags


def read_bag(path):
    """Depth frames, depth intrinsics and the depth->colour extrinsic from a RealSense .bag (ROS 1)."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS1_NOETIC)
    frames, K, units, tf = [], None, 0.001, np.eye(4)
    with Reader(path) as r:
        for c, t, raw in r.messages():
            if c.topic.endswith("Depth_0/info/camera_info"):
                K = ts.deserialize_ros1(raw, c.msgtype).K
            elif c.topic.endswith("Depth_Units/value"):
                units = float(ts.deserialize_ros1(raw, c.msgtype).data)
            elif c.topic.endswith("Color_0/tf/0"):
                m = ts.deserialize_ros1(raw, c.msgtype)
                q = [m.rotation.x, m.rotation.y, m.rotation.z, m.rotation.w]
                tf = to_T([m.translation.x, m.translation.y, m.translation.z], q)
            elif c.topic.endswith("Depth_0/image/data"):
                m = ts.deserialize_ros1(raw, c.msgtype)
                img = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width)
                frames.append((t / 1e9, img))
    return frames, K, units, tf


def spygrt(color_tf_is_depth_to_color=True):
    """SpyGRT's RealSense D415 recordings -> sequences in the calibration-board frame.
    SpyGRT calibrates in the colour frame, so T_board_depth = T_board_colour @ T_colour_depth."""
    import imageio.v3 as iio
    src = DATA / "spygrt" / "SampleData"
    for k, cal in SPYGRT_CAL.items():
        frames, K, units, tf = read_bag(src / f"Cam{k}_Obj.bag")
        T_board_color = np.loadtxt(src / "CalibrationResults" / cal)
        T_color_depth = tf if color_tf_is_depth_to_color else np.linalg.inv(tf)
        out = DATA / "seq" / f"spygrt_cam{k}"
        (out / "depth").mkdir(parents=True, exist_ok=True)
        lines = []
        for i, (t, img) in enumerate(frames):
            iio.imwrite(out / "depth" / f"{i:06d}.png", img)
            lines.append(f"{t - frames[0][0]:.6f} depth/{i:06d}.png")
        (out / "depth.txt").write_text("\n".join(lines) + "\n")
        setup = {"fx": K[0], "fy": K[4], "cx": K[2], "cy": K[5], "depth_scale": units,
                 "T_table_cam": (T_board_color @ T_color_depth).tolist(), "max_depth": 1.5,
                 "roi_min": SPYGRT_ROI[0], "roi_max": SPYGRT_ROI[1], "voxel": 0.003, "ref_voxel": 0.002}
        (out / "setup.json").write_text(json.dumps(setup, indent=1))
        print(f"{out}: {len(frames)} frames, {frames[-1][0] - frames[0][0]:.2f} s")


SPYGRT_ROI = ([-0.12, -0.13, 0.02], [0.12, 0.12, 0.13])  # the phantom only (board frame, z up)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["tum", "tless", "tless_v2", "spygrt"]
    for s in steps:
        globals()[s]()
