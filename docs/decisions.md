# Design decisions

Short records of the choices that shaped the code. Numbers refer to
[results/report.md](../results/report.md).

## D1. Depth sensor: structured light vs time-of-flight

**Question.** Which sensor type to build around, without buying hardware?

**How it was decided.** T-LESS scene 01 was recorded by a Primesense Carmine (structured
light) and a Kinect v2 (time-of-flight) at the same time, with the same ground-truth
poses. The same pipeline ran on both (report §5).

**What the data says (scene 01, ~0.75 m, 51 views, ~190 object instances per sensor):**

| | structured light (Primesense) | time-of-flight (Kinect v2) |
|---|---|---|
| fit error at the true pose (noise + bias) | 1.85 mm | **1.64 mm** |
| fit error after ICP (mostly random noise) | **1.16 mm** | 1.32 mm |
| ADD-S to ground truth after ICP | 2.03 mm | **1.70 mm** |
| converged from 10 mm / 5° | 71 % | 70 % |
| valid points on the object | 1059 | **1313** |

Time-of-flight sits closer to the true surface (less bias) and covers more pixels;
structured light is less noisy once aligned.

**Decision.** Build around an **active-stereo / structured-light camera (RealSense D415
class)**. A positioning monitor compares the sensor against a reference captured *by the same
sensor in the same place*, so a constant bias largely cancels, while random noise goes
straight into the frame-to-frame offset. Lower noise wins. Choose time-of-flight when the
reference is an external model (CAD, planning CT surface), where absolute bias matters more.
Either way: mount as close as the setup allows (stereo noise grows with distance squared), and
re-run this comparison on the actual candidate cameras before buying.

## D2. ICP variant: robust point-to-plane, written from scratch

- **Point-to-plane** instead of point-to-point: converges in a few iterations on smooth
  surfaces and lets the surface slide along itself, which is what a surface monitor needs.
- **Tukey weights with scale from the median absolute residual**: no fixed noise
  threshold, so the same code works at 0.3 mm (RealSense, close) and 10 mm (Kinect v1, far).
- **Coarse-to-fine correspondence gates** (20 → 8 → 4 mm by default, configurable per
  setup) and **warm start** from the previous frame: ~10 iterations per frame when tracking.
- **One k-d tree on the reference**, built once. Live points are only downsampled.
- **Degeneracy check from the same Hessian**: rotations about the cloud centre scaled by
  its radius, so all six eigenvalues are comparable; their ratio is the `cond` column.

Against Open3D and small_gicp on the same clouds (report §7) it matches or beats them on
accuracy and is in the same speed range.

## D3. No PCL, no OpenCV

Homebrew's PCL and OpenCV pull in VTK, Qt, ffmpeg and more (gigabytes). The project only
needed PNG decoding (libpng), a k-d tree (nanoflann), FPFH + RANSAC (about 150 lines in
`src/coarse.cpp`) and Eigen. Build time is seconds and the dependency list fits on one line.

## D4. Real-time: latest frame wins

A camera thread publishes frames into a single slot; the processing thread always takes the
newest one. If processing is slower than the camera, frames are dropped (and counted) rather
than queued, so decisions are never made on stale data. Latency from frame arrival to
decision is logged per frame.

## D5. What counts as "the object moved"

The rigid offset is reported **at the isocenter** (rotation about it, translation of it),
not about the camera or the table origin, because that is what a positioning system corrects.
Rotations are reported as R = Rz·Ry·Rx. HOLD needs 5 consecutive out-of-tolerance frames and is
released after 5 consecutive frames below 80 % of tolerance (hysteresis), so single noisy
frames never toggle the state.

## D6. Breathing is measured, not fitted

The breathing region is excluded from the rigid fit and measured separately as the mean
signed distance of the live surface to the reference along the reference normals. This keeps
the rigid offset stable while breathing (R7) and gives a breathing curve for free.
