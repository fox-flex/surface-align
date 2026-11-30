"""Compute all metrics from results/raw and write results/report.md + results/plots/*.png.

Every number in the README comes from this script.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAW, OUT = Path("results/raw"), Path("results")
PLOTS = OUT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
FPS = 30
TOL_MM, TOL_DEG, HOLD = 3.0, 1.0, 5
lines, checks = [], []


def md(s=""):
    lines.append(s)


def table(df, floatfmt=2):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda x: f"{x:.{floatfmt}f}" if np.isfinite(x) else "-")
    md("| " + " | ".join(df.columns) + " |")
    md("|" + "---|" * len(df.columns))
    for _, r in df.iterrows():
        md("| " + " | ".join(str(v) for v in r.values) + " |")
    md()


def check(req, what, ok, value):
    checks.append((req, what, "PASS" if ok else "FAIL", value))


def load_run(path):
    iso = np.array(open(path).readline().split()[2:5], float)
    return pd.read_csv(path, comment="#"), iso


def gt_offsets(gt_path, iso):
    """Ground-truth displacement (about the table origin) -> offset at the isocenter."""
    g = np.loadtxt(gt_path)
    Rg = R.from_quat(g[:, 4:8])
    t = (Rg.apply(iso) + g[:, 1:4] - iso) * 1000
    return t, Rg, g[:, 8]


def errors(d, gt_path, iso):
    t_gt, Rg, breath = gt_offsets(gt_path, iso)
    t_est = d[["tx_mm", "ty_mm", "tz_mm"]].values
    Re = R.from_euler("ZYX", d[["rz_deg", "ry_deg", "rx_deg"]].values, degrees=True)
    et = np.linalg.norm(t_est - t_gt, axis=1)
    er = np.degrees((Re * Rg.inv()).magnitude())
    return et, er, t_gt, Rg, breath


def first(mask, start=0):
    idx = np.flatnonzero(mask[start:])
    return start + idx[0] if len(idx) else None


# ---------------------------------------------------------------- synthetic
def synthetic():
    md("## 1. Synthetic phantom (exact ground truth)")
    md()
    md("Torso phantom on a table, one depth camera ~1.2 m away at an angle, stereo-like noise "
       "(σ ≈ 1.5 mm·z²), 1 % dropouts, 640×480 at 30 fps. Errors are at the isocenter.")
    md()
    rows = []
    res = {}
    for name in ["static", "steps", "drift", "breathing", "occlusion", "bump", "cylinder"]:
        p = RAW / "synthetic" / f"{name}.csv"
        if not p.exists():
            continue
        d, iso = load_run(p)
        et, er, t_gt, Rg, breath = errors(d, f"data/synthetic/{name}/gt.txt", iso)
        res[name] = (d, et, er, t_gt, Rg, breath)
        states = ", ".join(f"{k} {v}" for k, v in d.state.value_counts().items())
        rows.append({"scenario": name, "frames": len(d), "t err median": np.median(et), "t err p95": np.percentile(et, 95),
                     "t err max": et.max(), "r err p95 (deg)": np.percentile(er, 95), "states (frames)": states})
    table(pd.DataFrame(rows))

    if "static" in res:
        d = res["static"][0]
        sd = d[["tx_mm", "ty_mm", "tz_mm"]].std().values
        sr = d[["rx_deg", "ry_deg", "rz_deg"]].std().values
        md(f"**Repeatability (static, 10 s):** std x/y/z = {sd[0]:.3f} / {sd[1]:.3f} / {sd[2]:.3f} mm, "
           f"rotations {sr[0]:.3f} / {sr[1]:.3f} / {sr[2]:.3f} deg.")
        md()
        check("R2", "static repeatability ≤ 0.2 mm std per axis", sd.max() <= 0.2, f"{sd.max():.3f} mm")
        check("R4", "no false HOLD when nothing moves", (d.state == "OK").all(), f"{(d.state != 'OK').sum()} non-OK frames")

    if "steps" in res:
        d, et, er, t_gt, Rg, _ = res["steps"]
        mag_t = np.linalg.norm(t_gt, axis=1)
        mag_r = np.degrees(Rg.magnitude())
        settled = np.r_[True, np.diff(mag_t + mag_r) == 0]  # skip the frame where the step happens
        sel = settled & (mag_t <= 10.01) & (mag_r <= 5.01)
        p95t, p95r = np.percentile(et[sel], 95), np.percentile(er[sel], 95)
        md(f"**Known steps** (0.5–10 mm on each axis, 0.5–5° about each axis): translation error median "
           f"{np.median(et[sel]):.3f} mm, p95 {p95t:.3f} mm; rotation error p95 {p95r:.3f}°.")
        md()
        check("R1", "offset accuracy p95 ≤ 1 mm / 0.5° (steps up to 10 mm / 5°)", p95t <= 1 and p95r <= 0.5,
              f"{p95t:.2f} mm / {p95r:.2f}°")
        fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        t = d.t.values
        for k, c in enumerate("xyz"):
            ax[0].plot(t, t_gt[:, k], color=f"C{k}", lw=3, alpha=0.3)
            ax[0].plot(t, d[f"t{c}_mm"], color=f"C{k}", lw=1, label=f"{c}")
        eul = Rg.as_euler("ZYX", degrees=True)[:, ::-1]
        for k, c in enumerate("xyz"):
            ax[1].plot(t, eul[:, k], color=f"C{k}", lw=3, alpha=0.3)
            ax[1].plot(t, d[f"r{c}_deg"], color=f"C{k}", lw=1, label=f"about {c}")
        ax[0].set_ylabel("offset (mm)"), ax[1].set_ylabel("rotation (deg)"), ax[1].set_xlabel("time (s)")
        ax[0].legend(ncol=3), ax[1].legend(ncol=3)
        ax[0].set_title("Known steps: estimate (thin) vs truth (thick)")
        fig.tight_layout(), fig.savefig(PLOTS / "steps.png", dpi=110), plt.close(fig)
        md("![steps](plots/steps.png)")
        md()

    if "drift" in res:
        d, et, er, t_gt, Rg, _ = res["drift"]
        out = (np.linalg.norm(t_gt, axis=1) > TOL_MM) | (np.degrees(Rg.magnitude()) > TOL_DEG)
        i_out, i_hold = first(out), first(d.state.values == "HOLD")
        i_back = first(~out, i_out)
        i_ok = first(d.state.values == "OK", i_hold)
        delay_on, delay_off = (i_hold - i_out), (i_ok - i_back)
        md(f"**Drift:** truth leaves tolerance (3 mm / 1°) at frame {i_out}, HOLD raised at frame {i_hold} "
           f"({delay_on} frames = {delay_on / FPS * 1000:.0f} ms). Correction at frame {i_back}, released at "
           f"frame {i_ok} ({delay_off} frames).")
        md()
        check("R4", "HOLD within 6 frames of leaving tolerance; release within 6 frames", delay_on <= HOLD + 1 and delay_off <= HOLD + 1,
              f"{delay_on} / {delay_off} frames")
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(d.t, np.linalg.norm(t_gt, axis=1), lw=3, alpha=0.3, color="k", label="truth |t|")
        ax.plot(d.t, np.linalg.norm(d[["tx_mm", "ty_mm", "tz_mm"]].values, axis=1), color="k", lw=1, label="estimate |t|")
        ax.axhline(TOL_MM, color="C3", ls="--", lw=1, label="tolerance")
        hold = d.state.values == "HOLD"
        ax.fill_between(d.t, 0, ax.get_ylim()[1], where=hold, color="C3", alpha=0.12, label="HOLD")
        ax.set_xlabel("time (s)"), ax.set_ylabel("mm"), ax.legend(loc="upper left"), ax.set_title("Drift and correction")
        fig.tight_layout(), fig.savefig(PLOTS / "drift.png", dpi=110), plt.close(fig)
        md("![drift](plots/drift.png)")
        md()

    if "breathing" in res:
        d, et, er, t_gt, Rg, breath = res["breathing"]
        b = d.breath_mm.values
        r = np.corrcoef(b[30:], breath[30:])[0, 1]
        x = b[30:] - b[30:].mean()
        n = 1 << 16  # zero-padded FFT for a fine frequency grid
        f = np.fft.rfftfreq(n, 1 / FPS)[1:]
        rate = f[np.argmax(np.abs(np.fft.rfft(x, n))[1:])]
        sel = np.arange(len(d)) >= 30
        md(f"**Breathing:** chest signal vs truth correlation {r:.4f}; dominant rate {rate:.3f} Hz (truth 0.250 Hz); "
           f"rigid offset error while breathing: median {np.median(et[sel]):.3f} mm, max {et[sel].max():.3f} mm "
           f"(the chest region is excluded from the rigid fit).")
        md()
        check("R7", "breathing correlation ≥ 0.95, rate error ≤ 0.02 Hz, rigid error ≤ 0.5 mm",
              r >= 0.95 and abs(rate - 0.25) <= 0.02 and et[sel].max() <= 0.5, f"r={r:.3f}, {rate:.3f} Hz, {et[sel].max():.2f} mm")
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.plot(d.t, breath, lw=3, alpha=0.3, color="C0", label="truth: chest rise at peak (mm)")
        ax.plot(d.t, b, color="C0", lw=1, label="measured: mean surface change in chest ROI (mm)")
        ax.plot(d.t, d.tx_mm, color="C2", lw=1, label="rigid lateral offset (mm)")
        ax.set_xlabel("time (s)"), ax.legend(loc="upper right", fontsize=8), ax.set_title("Breathing + 2 mm shift at 10 s")
        fig.tight_layout(), fig.savefig(PLOTS / "breathing.png", dpi=110), plt.close(fig)
        md("![breathing](plots/breathing.png)")
        md()

    if "occlusion" in res:
        d, et, *_ = res["occlusion"]
        occ = (d.t >= 3.0) & (d.t < 7.0)
        md(f"**Occlusion:** a plate hides part of the abdomen for 4 s (inlier ratio {d.inliers[~occ].median():.2f} → "
           f"{d.inliers[occ].median():.2f}); error during occlusion max {et[occ].max():.3f} mm; states: "
           f"{d.state[occ].value_counts().to_dict()}.")
        md()
        check("R9", "partial occlusion: error ≤ 1 mm, no false alarm", et[occ].max() <= 1 and (d.state[occ] == "OK").all(),
              f"{et[occ].max():.2f} mm")

    if "bump" in res:
        d = res["bump"][0]
        i_bump = int(5.0 * FPS)
        i_cm = first(d.state.values == "CAMERA_MOVED")
        before_ok = (d.state.values[:i_bump] == "OK").all()
        md(f"**Camera bump** (3 mm + 0.5° at frame {i_bump}): CAMERA_MOVED at frame {i_cm}; "
           f"background offset before the bump median {d.bg_t_mm[:i_bump].median():.2f} mm, after {d.bg_t_mm[i_bump + 5:].median():.2f} mm.")
        md()
        check("R6", "CAMERA_MOVED within 3 frames of a bump, none before", i_cm is not None and i_cm - i_bump <= 3 and before_ok,
              f"{i_cm - i_bump if i_cm is not None else 'never'} frames")

    if "cylinder" in res:
        d, et, *_ = res["cylinder"]
        moving = d.t >= 1.0
        unc = (d.state[moving] == "UNCERTAIN").mean()
        md(f"**Degenerate shape** (cylinder rolling about / sliding along its own axis): UNCERTAIN in {unc * 100:.0f} % "
           f"of moving frames (degeneracy score median {d.cond.median():.5f} vs threshold 0.002; torso ≈ "
           f"{res['static'][0].cond.median():.4f}). The motion is unobservable, so the estimate itself is wrong "
           f"(median {np.median(et[moving]):.1f} mm) — which is exactly why it must not be reported as OK.")
        md()
        check("R5", "degenerate geometry is never reported as OK/HOLD", unc == 1.0, f"{unc * 100:.0f} % UNCERTAIN")
    return res


def realtime(res):
    md("## 2. Speed (Apple M4 Pro, CPU only)")
    md()
    rows = []
    for name, (d, *_) in res.items():
        rows.append({"sequence": name, "live points": int(d.n_live.median()), "ICP ms (p50)": d.icp_ms.median(),
                     "frame ms (p50)": d.proc_ms.median(), "frame ms (p99)": d.proc_ms.quantile(0.99)})
    table(pd.DataFrame(rows), 1)
    md("Frame time = depth → points → crop → downsample → rigid ICP → breathing → background check → state. "
       "PNG decoding is not included.")
    md()
    p = RAW / "realtime" / "breathing.csv"
    if p.exists():
        d, _ = load_run(p)
        dur = d.t.iloc[-1] - d.t.iloc[0]
        dropped = int(d.dropped.iloc[-1])
        md(f"**Real-time replay** (camera thread plays the 20 s breathing sequence at 30 fps): {len(d)} frames processed, "
           f"{dropped} dropped, latency from frame arrival to state p50 {d.latency_ms.median():.1f} ms, "
           f"p99 {d.latency_ms.quantile(0.99):.1f} ms.")
        md()
        p99 = max(dd.proc_ms.quantile(0.99) for name, (dd, *_) in res.items() if name != "cylinder")
        check("R3", "≥ 30 fps: frame p99 ≤ 33 ms (non-degenerate scenes), no dropped frames in real-time replay",
              p99 <= 33 and dropped == 0, f"p99 {p99:.1f} ms, {dropped} dropped")


# ---------------------------------------------------------------- coarse on the phantom
def coarse_phantom():
    p = RAW / "coarse_phantom.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d["ok"] = (d.t_err_mm < 1) & (d.r_err_deg < 0.5)
    md("## 3. Setup from a large offset (global registration on the phantom)")
    md()
    g = d.groupby(["init", "method"]).agg(trials=("ok", "size"), success=("ok", "mean"), ms=("ms", "median")).reset_index()
    g["success"] = (g.success * 100).map(lambda x: f"{x:.0f} %")
    table(g, 0)
    md("Success = within 1 mm / 0.5° of the truth after the first frame. FPFH + RANSAC runs once at setup; "
       "tracking afterwards is ICP only.")
    md()
    big = d[(d.method == "fpfh+ransac+icp")]
    check("R8", "setup recovers offsets up to 200 mm / 180° (≥ 95 %)", big.ok.mean() >= 0.95, f"{big.ok.mean() * 100:.0f} %")


# ---------------------------------------------------------------- T-LESS
def tless():
    files = sorted((RAW / "tless").glob("refine_*.csv"))
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files])
    md("## 4. Real depth: T-LESS (Primesense, industrial parts, BOP test split)")
    md()
    n_inst = len(d[d.init_mm == 0])
    md(f"{len(files)} scenes, {d.im.nunique() if 'im' in d else '?'} image ids, {n_inst} object instances "
       f"(visible fraction ≥ 0.5). Reference = CAD surface at the ground-truth pose; live = measured depth in "
       f"the object's visibility mask. ADD-S = mean distance to the closest model surface point (fair for symmetric parts).")
    md()
    g = d.groupby(["init_mm", "init_deg"]).agg(
        runs=("adds_conv_mm", "size"),
        converged=("adds_conv_mm", lambda x: (x < 0.5).mean() * 100),
        adds_vs_gt=("adds_gt_mm", "median"),
        rmse_after=("rmse_mm", "median"),
        rmse_at_gt=("gt_rmse_mm", "median"),
        ms=("ms", "median")).reset_index()
    g.columns = ["start offset mm", "deg", "runs", "same pose reached (%)", "ADD-S vs GT (mm)", "fit rmse after ICP (mm)", "fit rmse at GT pose (mm)", "ICP ms"]
    table(g, 2)
    md("- *same pose reached* = final ADD-S within 0.5 mm of the pose ICP reaches when started at the ground truth "
       "(convergence basin; independent of ground-truth error).")
    md("- ICP fits the measured depth better than the ground-truth pose does (rmse ~1.2 mm vs ~1.9 mm), so the ~2 mm "
       "ADD-S to the ground truth is mostly sensor bias and annotation error, not tracking error.")
    md()
    x = d[d.init_mm > 0].copy()
    x["confident"] = (x.cond >= 0.002) & (x.inliers >= 0.6) & (x.rmse_mm <= 4)
    x["wrong"] = x.adds_conv_mm >= 2
    g = x.groupby(["init_mm", "init_deg"]).apply(lambda v: pd.Series({
        "runs flagged UNCERTAIN (%)": (~v.confident).mean() * 100,
        "wrong (> 2 mm) among confident (%)": v.wrong[v.confident].mean() * 100,
        "wrong (> 2 mm) among flagged (%)": v.wrong[~v.confident].mean() * 100}), include_groups=False).reset_index()
    g.columns = ["start offset mm", "deg"] + list(g.columns[2:])
    md("**Would the monitor have caught the failures?** Same runs, split by the quality gate used in tracking "
       "(degeneracy score ≥ 0.002, inliers ≥ 0.6, rmse ≤ 4 mm):")
    md()
    table(g, 1)
    md("At small offsets the gate does **not** separate failures from successes on T-LESS: most failures are small, "
       "nearly symmetric parts seen from one side, where a slightly wrong pose fits the depth as well as the right one, "
       "so no fit-quality measure can tell them apart. The gate only becomes informative for large offsets. In the "
       "monitor this is handled by design: tracking starts from a verified setup pose and moves by at most a few mm "
       "per frame, and large jumps go through the global step.")
    md()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for (mm, deg), x in d.groupby(["init_mm", "init_deg"]):
        v = np.sort(x.adds_conv_mm.values)
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), label=f"{mm:.0f} mm / {deg:.0f}°")
    ax.set_xscale("symlog", linthresh=0.1), ax.set_xlim(0, 100), ax.axvline(0.5, color="k", ls=":", lw=1)
    ax.set_xlabel("ADD-S to the converged pose (mm)"), ax.set_ylabel("fraction of runs"), ax.legend(fontsize=8)
    ax.set_title("T-LESS: convergence from random start offsets")
    fig.tight_layout(), fig.savefig(PLOTS / "tless_convergence.png", dpi=110), plt.close(fig)
    md("![tless](plots/tless_convergence.png)")
    md()
    cf = sorted((RAW / "tless").glob("coarse_*.csv"))
    if cf:
        c = pd.concat([pd.read_csv(f) for f in cf])
        md(f"**Global registration on T-LESS** (FPFH + RANSAC from any pose, {len(c)} runs): "
           f"{(c.adds_conv_mm < 0.5).mean() * 100:.0f} % reach the converged pose, "
           f"{(c.adds_conv_mm < 5).mean() * 100:.0f} % within 5 mm ADD-S. Small, texture-less, often symmetric "
           f"parts seen from one side are a known weak case for FPFH (on the larger phantom it succeeds every time, section 3).")
        md()


def sensors():
    a, b = RAW / "sensor" / "primesense_01.csv", RAW / "sensor" / "kinect_01.csv"
    if not (a.exists() and b.exists()):
        return
    md("## 5. Sensor comparison: structured light vs time-of-flight (T-LESS scene 01)")
    md()
    rows = []
    for name, p in [("Primesense Carmine 1.09 (structured light)", a), ("Kinect v2 (time-of-flight)", b)]:
        d = pd.read_csv(p)
        z = d[d.init_mm == 0]
        s = d[d.init_mm > 0]
        rows.append({"sensor": name, "instances": len(z), "live pts (median)": int(z.n_live.median()),
                     "fit rmse at GT (mm)": z.gt_rmse_mm.median(), "fit rmse after ICP (mm)": z.rmse_mm.median(),
                     "ADD-S vs GT (mm)": z.adds_gt_mm.median(), "same pose from 10 mm/5° (%)": (s.adds_conv_mm < 0.5).mean() * 100})
    table(pd.DataFrame(rows), 2)
    md("Same scene, same objects, same ground truth, same pipeline. See docs/decisions.md (D1) for the conclusion.")
    md()


def tum():
    files = sorted((RAW / "tum").glob("*.csv"))
    if not files:
        return
    md("## 6. Real depth: TUM RGB-D (hand-held Kinect v1, motion-capture ground truth)")
    md()
    md("The camera moves around a static desk scene; the monitor treats the first frame as the reference and "
       "reports how the scene moved relative to the camera. This is far outside the intended use (motions up to "
       "0.2–0.8 m and up to 90°, Kinect v1 noise at 1–3 m), so it is a stress test: the useful question is whether "
       "the monitor knows when it cannot be trusted.")
    md()
    rows = []
    for f in files:
        name = f.stem
        d, iso = load_run(f)
        et, er, t_gt, Rg, _ = errors(d, f"data/seq/tum_{name}/gt.txt", iso)
        g = np.loadtxt(f"data/seq/tum_{name}/gt.txt")
        Re = R.from_euler("ZYX", d[["rz_deg", "ry_deg", "rx_deg"]].values, degrees=True)
        te = d[["tx_mm", "ty_mm", "tz_mm"]].values / 1000 + iso - Re.apply(iso)
        ec = np.linalg.norm(te - g[:, 1:4], axis=1) * 1000
        wrong = (er > 5) | (ec > 50)
        conf = d.state.isin(["OK", "HOLD"]).values  # gate used for TUM: inliers >= 0.3
        strict = conf & (d.inliers.values >= 0.6)    # default gate: inliers >= 0.6
        rows.append({"sequence": name, "frames": len(d), "max motion (mm / deg)": f"{np.linalg.norm(g[:, 1:4], axis=1).max() * 1000:.0f} / {np.degrees(Rg.magnitude()).max():.0f}",
                     "confident, loose gate": int(conf.sum()), "…of which wrong": int((conf & wrong).sum()),
                     "confident, default gate": int(strict.sum()), "…of which wrong ": int((strict & wrong).sum()),
                     "camera err when confident (default gate), median mm": np.median(ec[strict]) if strict.any() else np.nan,
                     "ms/frame": d.proc_ms.median()})
    table(pd.DataFrame(rows), 1)
    md("*Wrong* = more than 5° or 50 mm from motion capture. The TUM setups loosen the inlier gate to 0.3 so that "
       "hand-held frames are not all flagged; that lets wrong poses through once the camera is 200 mm+ from the "
       "reference view (fr2/xyz moves up to 1 m). With the default gate (0.6) almost none get through. "
       "Keep the default gate.")
    md()
    md("On the first frames of fr1/xyz our result matches Open3D's ICP within ~1 mm, and both differ from motion "
       "capture by 3–7 mm / 0.2–0.8° (section 7 has the full comparison), so the remaining error is a property of the "
       "data (Kinect v1 depth, hand-held motion, shrinking overlap), not of this implementation.")
    md()


def baselines():
    p = RAW / "baselines.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    md("## 7. Baselines on the same clouds")
    md()
    md("Same reference and the same downsampled live clouds (dumped by `align --dump`), same warm start "
       "(previous frame's result), same correspondence gates. Times are registration only.")
    md()
    g = d.groupby(["sequence", "method"]).agg(frames=("t_err_mm", "size"), t_med=("t_err_mm", "median"),
                                               t_p95=("t_err_mm", lambda x: np.percentile(x, 95)),
                                               r_p95=("r_err_deg", lambda x: np.percentile(x, 95)),
                                               ms=("ms", "median")).reset_index()
    g.columns = ["sequence", "method", "frames", "t err median (mm)", "t err p95 (mm)", "r err p95 (deg)", "ms/frame"]
    table(g, 3)


def spygrt():
    files = sorted((RAW / "spygrt").glob("*.csv"))
    if not files:
        return
    md("## 8. Real RealSense D415 recordings (SpyGRT sample data)")
    md()
    p = RAW / "spygrt" / "summary.json"
    if p.exists():
        s = json.loads(p.read_text())
        for k, v in s.items():
            md(f"- {k}: {v}")
        md()
    if (PLOTS / "spygrt.png").exists():
        md("![spygrt](plots/spygrt.png)")
        md()


def requirements():
    md("## Requirement checks")
    md()
    table(pd.DataFrame(checks, columns=["req", "check", "result", "measured"]))


if __name__ == "__main__":
    md("# surface-align: verification report")
    md()
    md("Generated by `tools/evaluate.py` from `results/raw/`. Do not edit by hand.")
    md()
    body_start = len(lines)
    res = synthetic()
    realtime(res)
    coarse_phantom()
    tless()
    sensors()
    tum()
    baselines()
    spygrt()
    body = lines[body_start:]
    del lines[body_start:]
    requirements()
    lines.extend(body)
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(f"{c[0]} {c[2]}: {c[1]} ({c[3]})" for c in checks))
