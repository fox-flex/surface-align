"""Setup from a large offset: the phantom is moved by a known random offset (the live cloud is
transformed, the tracker starts at the reference pose) and the first frame must report it,
with and without FPFH + RANSAC."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

rng = np.random.default_rng(0)
rows = []
with tempfile.TemporaryDirectory() as tmp:
    for mm, deg in [(30, 15), (100, 45), (200, 90), (200, 180)]:
        for seed in range(20):
            axis, d = rng.normal(size=3), rng.normal(size=3)
            Rd = R.from_rotvec(np.radians(deg) * axis / np.linalg.norm(axis))
            t = d / np.linalg.norm(d) * mm
            rz, ry, rx = Rd.as_euler("ZYX", degrees=True)
            arg = ",".join(f"{v:.6f}" for v in [*t, rx, ry, rz])
            for method, flag in [("icp only", []), ("fpfh+ransac+icp", ["--coarse"])]:
                out = Path(tmp) / "r.csv"
                subprocess.run(["build/align", "data/synthetic/static", "--out", str(out), "--max-frames", "1",
                                "--displace", arg, *flag], check=True, capture_output=True)
                o = pd.read_csv(out, comment="#").iloc[0]
                Re = R.from_euler("ZYX", [o.rz_deg, o.ry_deg, o.rx_deg], degrees=True)
                rows.append({"init": f"{mm} mm / {deg}°", "seed": seed, "method": method,
                             "t_err_mm": float(np.linalg.norm([o.tx_mm - t[0], o.ty_mm - t[1], o.tz_mm - t[2]])),
                             "r_err_deg": float(np.degrees((Re * Rd.inv()).magnitude())), "ms": float(o.proc_ms)})
Path("results/raw").mkdir(parents=True, exist_ok=True)
d = pd.DataFrame(rows)
d.to_csv("results/raw/coarse_phantom.csv", index=False)
print(d.assign(ok=(d.t_err_mm < 1) & (d.r_err_deg < 0.5)).groupby(["init", "method"]).ok.mean())
