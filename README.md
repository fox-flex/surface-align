# surface-align

**Real-time surface-guided alignment and drift monitoring in C++.** A depth camera watches
an object on a table (an industrial part, or a phantom standing in for a person on a
couch). The system rebuilds the visible surface every frame, registers it to a reference
surface captured at setup, and reports:

- the **6-DoF offset at the isocenter** (mm and degrees), i.e. the correction needed to put the object back;
- a **state**: `OK`, `HOLD` (out of tolerance), `UNCERTAIN` (the measurement cannot be trusted) or
  `CAMERA_MOVED` (the camera itself was knocked);
- a **breathing signal** from a chest region that is kept out of the rigid fit.

The algorithms are classical: robust point-to-plane ICP, FPFH + RANSAC, and a degeneracy check
on the ICP Hessian, all written from scratch on Eigen. There is no deep learning, no GPU, and no PCL or OpenCV.

![demo](docs/demo.gif)

*Drift scenario. Colour = live surface minus reference (mm). The phantom drifts about 1 mm/s; `HOLD`
fires 3 frames after the offset crosses 3 mm and clears after the correction. The blank band
is the chest region, which is excluded from the rigid fit and tracked as breathing instead.*

## Results

All numbers below come from [`results/report.md`](results/report.md), which `scripts/run_all.sh`
regenerates. Hardware: Apple M4 Pro, CPU only.

| What | Result |
|---|---|
| Accuracy on known steps of 0.5–10 mm / 0.5–5° (synthetic phantom, exact truth) | **0.09 mm median, 0.22 mm p95, 0.10° p95** |
| Noise floor with nothing moving | 0.09 mm std (synthetic, ~1.2 m), **≤ 0.05 mm on real RealSense D415 recordings** |
| Speed per 640×480 frame, whole pipeline (ICP alone) | **~15 ms (3.2 ms)**; real-time replay at 30 fps with 0 dropped frames, p99 latency 23 ms |
| Alarm latency | `HOLD` 3 frames (100 ms) after the object leaves tolerance |
| Unobservable motion (cylinder rolling on its axis) | `UNCERTAIN` on 100 % of frames, never a confident wrong number |
| Knocked camera (3 mm + 0.5°) | `CAMERA_MOVED` on the same frame |
| Breathing | correlation 0.999 with truth, rate exact; rigid offset stays within 0.31 mm |
| Setup from any starting pose (200 mm / 180°) | 100 % with FPFH + RANSAC, 0 % with ICP alone |
| Against Open3D and small_gicp on identical clouds | lowest translation error of 5 methods (0.084 mm median); 4× faster than Open3D ICP, 15× faster than Open3D multi-scale ICP with SpyGRT's settings |
| Real depth, T-LESS (5,852 object instances) | ICP fits the depth better than the annotated pose does (1.2 vs 1.8 mm rmse) |

Requirement checks R1–R9 ([docs/requirements.md](docs/requirements.md)): **all PASS** (see the
top of the report).

## How it works

```
depth frame ──► points in table frame ──► crop to ROI ──► voxel downsample
                                                │
     reference (captured at setup, normals) ◄───┤
                                                ▼
                  robust point-to-plane ICP, warm-started from the previous frame
                  (Tukey weights, MAD scale, 20→8→4 mm gates, trust region)
                                                │
          ┌──────────────────┬──────────────────┼───────────────────┐
          ▼                  ▼                  ▼                   ▼
   offset at isocenter   quality gate:      breathing ROI:      background ROI:
   (mm, deg)             inliers, rmse,     mean signed          separate ICP on
                         Hessian degeneracy distance to ref      fixed structures
          └──────────────────┴────────┬─────────┴───────────────────┘
                                      ▼
                 state machine: OK / HOLD (5-frame hysteresis) / UNCERTAIN / CAMERA_MOVED
```

- **Reference.** The first 10 frames are averaged per pixel, cropped to the ROI, downsampled to
  2 mm and given PCA normals. One k-d tree is built once (nanoflann).
- **Tracking.** Point-to-plane ICP with Tukey weights; the scale comes from the median absolute
  residual, so one code path works at 0.3 mm and at 10 mm noise. Each update step is capped
  (trust region), and when the fit is lost, tracking retries from the reference pose.
- **Can the result be trusted?** The eigenvalues of the ICP Hessian, with rotations about the cloud
  centre scaled by the cloud radius, show whether some direction is unconstrained (e.g. a
  cylinder can roll). If so, the state is `UNCERTAIN`.
- **Setup from any pose.** FPFH features with mutual matching and RANSAC (with edge-length
  pre-rejection), in `src/coarse.cpp`.
- **Real time.** A camera thread publishes into a single slot and the newest frame always
  wins, so decisions are never made on stale frames. Per-frame latency is logged.

Design choices and why: [docs/decisions.md](docs/decisions.md). The sensor choice (structured
light vs time-of-flight) was made from data and is decision D1.

## Repository

```
src/            surface_align.hpp + io, cloud, icp, coarse (FPFH+RANSAC), monitor   (~1 100 lines C++)
apps/align      run the monitor on a depth sequence -> CSV (offsets, state, timing)
apps/tless_eval registration accuracy on BOP/T-LESS real depth with ground truth
tests/          GoogleTest: ICP recovery, robustness, degeneracy, state machine, geometry
tools/          Python: synthetic data, dataset preparation, baselines, evaluation, plots
scripts/        download_data.sh, run_all.sh
docs/           requirements & risks, design decisions, demo GIF
results/        report.md + plots (raw CSVs are not committed)
```

## Run it (macOS / Linux)

```bash
brew install cmake eigen nanoflann nlohmann-json googletest tbb libpng uv
```
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy pandas open3d matplotlib imageio pyyaml rosbags small_gicp
```
```bash
scripts/download_data.sh
```
```bash
scripts/run_all.sh
```

`run_all.sh` builds, runs the unit tests, generates the synthetic sequences, prepares the
public datasets, runs every experiment and rewrites `results/report.md`. It takes about 25
minutes, and most of that is the T-LESS sweep and the Python baselines.

**Your own data.** A sequence is a folder with `depth.txt` (lines `timestamp path/to/16bit.png`)
and `setup.json` (`fx fy cx cy depth_scale`, plus optionally `T_table_cam`, `isocenter`,
`roi_min/max`, `breath_roi_min/max`, `bg_roi_min/max`, tolerances). Run it with
`build/align <folder> --out result.csv [--realtime] [--coarse]`. See `tools/make_synthetic.py`
for a complete example.

## Data

No data was collected for this project. Every number comes from these sources:

| Source | What it tests | Licence |
|---|---|---|
| Synthetic phantom (`tools/make_synthetic.py`) | exact-truth accuracy, steps, drift, breathing, occlusion, knocked camera, degenerate shape | generated |
| [T-LESS](https://cmp.felk.cvut.cz/t-less) via [BOP](https://bop.felk.cvut.cz/datasets) | real structured-light depth of industrial parts with CAD models and annotated poses; structured light vs time-of-flight | CC BY 4.0 |
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) | real Kinect v1 sequences with motion capture, used as a stress test | CC BY 4.0 |
| [SpyGRT](https://github.com/Image-X-Institute/SpyGRT) sample recordings | real Intel RealSense D415, two calibrated cameras | MIT |

## Limitations

- **No physical test rig.** Sub-millimetre claims rest on synthetic data with exact truth. On real
  data the ground truth itself carries millimetre-level error (T-LESS annotations, TUM motion capture),
  so real data shows behaviour, not sub-millimetre accuracy.
- **Small, symmetric parts.** On T-LESS, ICP from a 10 mm / 5° offset reaches the same pose in 64 % of
  runs. The failures are tiny, near-symmetric parts, where a wrong pose fits the depth as well as the
  right one, so the quality gate cannot flag them. FPFH global registration succeeds in only 9 % of runs
  (39 % within 5 mm). On the larger phantom it succeeds every time.
- **Hand-held, large motion (TUM).** Errors are around 30 mm. Open3D and small_gicp produce the same
  errors on the same clouds, so this is a limit of the data and setup, not of this implementation.
  The TUM runs used a loosened inlier gate (0.3), and that let 532 wrong poses through as confident on
  fr2/xyz, once the camera was 200 mm or more from the reference view. With the default gate (0.6), 1
  wrong pose gets through across all three sequences. Keep the default gate.
- **The breathing region must cover all the moving anatomy.** In an earlier phantom, breathing
  that reached outside the excluded box biased the rigid offset by 1.6 mm at a 6 mm chest rise.
- **Two cameras.** On the SpyGRT recordings, the shipped calibration puts the two cameras' views of the
  same phantom about 7 mm / 1.2° apart, which is why a surface-based cross-camera check is worth
  having. This repo processes one camera per run.

## Credits

Point-to-plane ICP (Chen & Medioni 1991), FPFH (Rusu et al. 2009), robust Tukey weights; SpyGRT
(University of Sydney) for the sample recordings and as a baseline configuration; datasets as listed above.
