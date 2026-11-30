"""Real RealSense D415 data (SpyGRT sample recordings): noise floor of each camera and how well
the two calibrated cameras agree about the same object."""
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial.transform import Rotation as R

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("results/raw/spygrt")
OUT.mkdir(parents=True, exist_ok=True)
summary, refs = {}, {}
for k in (1, 2):
    seq, dump = f"data/seq/spygrt_cam{k}", OUT / f"dump_cam{k}"
    subprocess.run(["build/align", seq, "--out", str(OUT / f"cam{k}.csv"), "--dump", str(dump)], check=True, capture_output=True)
    d = pd.read_csv(OUT / f"cam{k}.csv", comment="#")
    sd = d[["tx_mm", "ty_mm", "tz_mm"]].std().values
    summary[f"camera {k}: frames / noise floor (std x, y, z)"] = (
        f"{len(d)} frames over {d.t.iloc[-1]:.2f} s; {sd[0]:.3f} / {sd[1]:.3f} / {sd[2]:.3f} mm; "
        f"rotation std max {d[['rx_deg', 'ry_deg', 'rz_deg']].std().max():.3f}°; fit rmse {d.rmse_mm.median():.2f} mm; "
        f"states {d.state.value_counts().to_dict()}; {d.proc_ms.median():.1f} ms/frame")
    refs[k] = np.fromfile(dump / "ref.bin", np.float32).reshape(-1, 6).astype(np.float64)

# Cross-camera check: register camera 2's reference surface onto camera 1's (both already in the
# board frame from SpyGRT's calibration). The residual transform is the calibration disagreement.
pc = {}
for k, r in refs.items():
    pc[k] = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(r[:, :3]))
    pc[k].normals = o3d.utility.Vector3dVector(r[:, 3:])
T = np.eye(4)
reg = o3d.pipelines.registration
for gate in (0.02, 0.01, 0.005):
    res = reg.registration_icp(pc[2], pc[1], gate, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=gate / 2)))
    T = res.transformation
c = refs[1][:, :3].mean(0)
shift = np.linalg.norm(T[:3, :3] @ c + T[:3, 3] - c) * 1000
rot = np.degrees(R.from_matrix(T[:3, :3]).magnitude())
before = np.median(np.asarray(pc[2].compute_point_cloud_distance(pc[1]))) * 1000
after_pc = o3d.geometry.PointCloud(pc[2]).transform(T)
after = np.median(np.asarray(after_pc.compute_point_cloud_distance(pc[1]))) * 1000
summary["two-camera agreement (SpyGRT calibration)"] = (
    f"camera 2's surface sits {shift:.1f} mm / {rot:.2f}° from camera 1's at the object centre; "
    f"median surface distance {before:.1f} mm before, {after:.1f} mm after aligning (overlap fitness {res.fitness:.2f})")
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, col in ((1, "C0"), (2, "C3")):
    p = refs[k][::3]
    ax[0].scatter(p[:, 0], p[:, 1], s=0.3, c=col, label=f"camera {k}")
    ax[1].scatter(p[:, 0], p[:, 2], s=0.3, c=col)
ax[0].set_title("object surface, top view (board frame)"), ax[0].set_aspect("equal"), ax[0].legend(markerscale=10)
ax[1].set_title("side view"), ax[1].set_aspect("equal")
for a in ax:
    a.set_xlabel("x (m)")
fig.tight_layout(), fig.savefig("results/plots/spygrt.png", dpi=110)
print(json.dumps(summary, indent=1))
