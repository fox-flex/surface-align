"""Compare our ICP with Open3D and small_gicp on exactly the same clouds.

`align --dump` writes the reference (points + normals) and every frame's downsampled live
cloud. Each method tracks frame by frame, warm-started from its own previous result, and
is scored against the ground truth at the isocenter.
"""
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
import small_gicp
from scipy.spatial.transform import Rotation as R

SEQS = [("synthetic_steps", "data/synthetic/steps", None),
        ("tum_freiburg1_xyz", "data/seq/tum_freiburg1_xyz", 300)]
THREADS = 8
reg = o3d.pipelines.registration
treg = o3d.t.pipelines.registration


def offsets(M, iso):
    return M[:3, :3] @ iso + M[:3, 3] - iso, R.from_matrix(M[:3, :3])


def run(name, seq, nmax):
    dump = Path("results/raw/dump") / name
    csv = Path("results/raw/baselines") / f"ours_{name}.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["build/align", seq, "--out", str(csv), "--dump", str(dump)] + (["--max-frames", str(nmax)] if nmax else [])
    subprocess.run(cmd, check=True, capture_output=True)
    iso = np.array(open(csv).readline().split()[2:5], float)
    ours = pd.read_csv(csv, comment="#")
    gates = json.loads(Path(seq, "setup.json").read_text()).get("icp_gates", [0.02, 0.008, 0.004])
    g = np.loadtxt(Path(seq) / "gt.txt")[: len(ours)]
    ref = np.fromfile(dump / "ref.bin", np.float32).reshape(-1, 6).astype(np.float64)
    lives = [np.fromfile(dump / f"{i}.bin", np.float32).reshape(-1, 3).astype(np.float64) for i in range(len(ours))]

    # Open3D legacy
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref[:, :3]))
    tgt.normals = o3d.utility.Vector3dVector(ref[:, 3:])
    # Open3D tensor (SpyGRT settings: reference -> live, normals on live)
    ref_t = o3d.t.geometry.PointCloud(o3d.core.Tensor(ref[:, :3]))
    spy_crit = [treg.ICPConvergenceCriteria(1e-9, 1e-9, it) for it in (50, 30, 14, 7, 3)]
    spy_method = treg.TransformationEstimationPointToPlane(
        treg.robust_kernel.RobustKernel(treg.robust_kernel.RobustKernelMethod.GeneralizedLoss, 0.003))
    # small_gicp
    sg_tgt = small_gicp.PointCloud(ref[:, :3])
    sg_tree = small_gicp.KdTree(sg_tgt, num_threads=THREADS)
    small_gicp.estimate_normals_covariances(sg_tgt, sg_tree, num_neighbors=20, num_threads=THREADS)

    state = {m: np.eye(4) for m in ["open3d", "spygrt", "sg_plane", "sg_gicp"]}
    rows = []
    for i, live in enumerate(lives):
        res = {}
        t0 = time.perf_counter()
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(live))
        T = state["open3d"]
        for gate in gates:
            T = reg.registration_icp(src, tgt, gate, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=gate / 2)),
                                     reg.ICPConvergenceCriteria(max_iteration=30)).transformation
        state["open3d"] = T
        res["Open3D point-to-plane (Tukey, same gates)"] = (np.linalg.inv(T), time.perf_counter() - t0)

        t0 = time.perf_counter()
        live_t = o3d.t.geometry.PointCloud(o3d.core.Tensor(live))
        live_t.estimate_normals(30, 0.012)
        M = treg.multi_scale_icp(ref_t, live_t, o3d.utility.DoubleVector([0.05, 0.01, 0.005, 0.003, 0.001]), spy_crit,
                                 o3d.utility.DoubleVector([0.1, 0.05, 0.01, 0.008, 0.005]),
                                 o3d.core.Tensor(state["spygrt"]), spy_method).transformation.numpy()
        state["spygrt"] = M
        res["Open3D multi-scale ICP (SpyGRT settings)"] = (M, time.perf_counter() - t0)

        for key, label, kind in [("sg_plane", "small_gicp point-to-plane", "PLANE_ICP"), ("sg_gicp", "small_gicp GICP", "GICP")]:
            t0 = time.perf_counter()
            s = small_gicp.PointCloud(live)
            if kind == "GICP":
                small_gicp.estimate_normals_covariances(s, num_neighbors=20, num_threads=THREADS)
            T = state[key]
            for gate in gates:
                T = small_gicp.align(sg_tgt, s, sg_tree, T, registration_type=kind, max_correspondence_distance=gate,
                                     num_threads=THREADS, max_iterations=30).T_target_source
            state[key] = T
            res[label] = (np.linalg.inv(T), time.perf_counter() - t0)

        Rg = R.from_quat(g[i, 4:8])
        t_gt = Rg.apply(iso) + g[i, 1:4] - iso
        for label, (M, dt) in res.items():
            t, Re = offsets(M, iso)
            rows.append({"sequence": name, "method": label, "frame": i, "t_err_mm": np.linalg.norm(t - t_gt) * 1000,
                         "r_err_deg": np.degrees((Re * Rg.inv()).magnitude()), "ms": dt * 1000})
        o = ours.iloc[i]
        Re = R.from_euler("ZYX", [o.rz_deg, o.ry_deg, o.rx_deg], degrees=True)
        rows.append({"sequence": name, "method": "surface-align (this repo, C++)", "frame": i,
                     "t_err_mm": np.linalg.norm(np.array([o.tx_mm, o.ty_mm, o.tz_mm]) / 1000 - t_gt) * 1000,
                     "r_err_deg": np.degrees((Re * Rg.inv()).magnitude()), "ms": o.icp_ms})
    return rows


if __name__ == "__main__":
    rows = []
    for name, seq, nmax in SEQS:
        if Path(seq).exists():
            rows += run(name, seq, nmax)
    d = pd.DataFrame(rows)
    d.to_csv("results/raw/baselines.csv", index=False)
    print(d.groupby(["sequence", "method"])[["t_err_mm", "r_err_deg", "ms"]].median().round(3))
