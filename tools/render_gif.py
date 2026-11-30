"""Demo GIF: live surface coloured by distance to the reference + offsets + state, drift scenario."""
import json
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEQ = Path("data/synthetic/drift")
DUMP = Path("results/raw/dump/drift")
CSV = Path("results/raw/demo_drift.csv")
subprocess.run(["build/align", str(SEQ), "--out", str(CSV), "--dump", str(DUMP)], check=True, capture_output=True)

s = json.loads((SEQ / "setup.json").read_text())
T = np.array(s["T_table_cam"])
lo, hi = np.array(s["roi_min"]), np.array(s["roi_max"])
ref = np.fromfile(DUMP / "ref.bin", np.float32).reshape(-1, 6)
tree = cKDTree(ref[:, :3])
d = pd.read_csv(CSV, comment="#")
frames = [l.split()[1] for l in (SEQ / "depth.txt").read_text().splitlines()]
COL = {"OK": "#2e7d32", "HOLD": "#c62828", "UNCERTAIN": "#ef6c00", "CAMERA_MOVED": "#6a1b9a"}

images, box = [], None
for i in range(0, len(frames), 4):
    z = imageio.imread(SEQ / frames[i]).astype(float) * s["depth_scale"]
    v, u = np.nonzero(z > 0)
    zz = z[v, u]
    P = np.stack([(u - s["cx"]) * zz / s["fx"], (v - s["cy"]) * zz / s["fy"], zz], 1) @ T[:3, :3].T + T[:3, 3]
    m = np.all((P > lo) & (P < hi), 1)
    dist, idx = tree.query(P[m], distance_upper_bound=0.03)
    ok = np.isfinite(dist)
    sd = np.full(m.sum(), np.nan)
    sd[ok] = np.sum((P[m][ok] - ref[idx[ok], :3]) * ref[idx[ok], 3:], 1) * 1000
    img = np.full(z.shape, np.nan)
    img[v[m], u[m]] = sd
    if box is None:  # crop to the region of interest seen in the first frame
        box = (u[m].min() - 25, u[m].max() + 25, v[m].max() + 25, v[m].min() - 25)

    fig = plt.figure(figsize=(9, 3.4), dpi=72)
    ax = fig.add_axes([0.01, 0.05, 0.42, 0.85])
    ax.imshow(np.where(z > 0, z, np.nan), cmap="gray_r", alpha=0.35)
    im = ax.imshow(img, cmap="RdBu_r", vmin=-6, vmax=6)
    ax.set_xlim(box[0], box[1]), ax.set_ylim(box[2], box[3]), ax.axis("off")
    ax.set_title("live surface vs reference (mm)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
    st = d.state.iloc[i]
    fig.text(0.02, 0.93, st, color="white", fontsize=11, weight="bold", bbox=dict(facecolor=COL[st], edgecolor="none"))
    ax2 = fig.add_axes([0.52, 0.18, 0.46, 0.7])
    for c, col in zip("xyz", ("C0", "C1", "C2")):
        ax2.plot(d.t, d[f"t{c}_mm"], color=col, lw=1, label=f"{c} (mm)")
    ax2.plot(d.t, d.rz_deg, color="C4", lw=1, ls="--", label="rot z (°)")
    ax2.axhline(3, color="C3", lw=0.8, ls=":")
    ax2.axvline(d.t.iloc[i], color="k", lw=0.8)
    ax2.set_xlabel("time (s)", fontsize=8), ax2.tick_params(labelsize=7), ax2.legend(fontsize=7, loc="upper left")
    o = d.iloc[i]
    ax2.set_title(f"offset at isocenter: {o.tx_mm:+.1f} {o.ty_mm:+.1f} {o.tz_mm:+.1f} mm, rz {o.rz_deg:+.2f}°", fontsize=9)
    fig.canvas.draw()
    images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)

Path("docs").mkdir(exist_ok=True)
imageio.mimsave("docs/demo.gif", images, duration=0.133, loop=0)
print(f"docs/demo.gif: {len(images)} frames")
