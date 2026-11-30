# Requirements, risks and how each is verified

A light version of what a regulated product would keep (IEC 62304-style traceability):
every requirement has an ID, a check that runs automatically, and a place where the result
is recorded. `tools/evaluate.py` prints PASS/FAIL for each check into
[results/report.md](../results/report.md).

## Requirements

| ID | Requirement | Verified by |
|---|---|---|
| R1 | Offsets of 0.5–10 mm and 0.5–5° are measured with p95 error ≤ 1 mm / 0.5° at the isocenter | `synthetic/steps` → report §1 |
| R2 | With nothing moving, the reported offset varies by ≤ 0.2 mm (std per axis) | `synthetic/static` → §1; real D415 → §8 |
| R3 | ≥ 30 fps on 640×480 depth on a laptop CPU (frame p99 ≤ 33 ms); no frames dropped in real-time replay | `align --realtime` → §2 |
| R4 | HOLD is raised within 6 frames (200 ms at 30 fps) of the object leaving tolerance (3 mm / 1°) and released within 6 frames of it returning below 80 %; no HOLD when nothing moves | `synthetic/drift`, `synthetic/static` → §1; unit test `Monitor.StateMachine` |
| R5 | When the geometry cannot constrain all 6 DoF the system reports UNCERTAIN, never OK/HOLD | `synthetic/cylinder` → §1; unit test `Icp.FlagsDegenerateGeometry` |
| R6 | A knocked camera (3 mm / 0.5°) is reported as CAMERA_MOVED within 3 frames, and stays reported | `synthetic/bump` → §1; unit test `Monitor.StateMachine` |
| R7 | Breathing: chest signal correlates ≥ 0.95 with the truth, rate within 0.02 Hz, and breathing does not move the rigid offset by more than 0.5 mm | `synthetic/breathing` → §1 |
| R8 | Setup works from any starting pose: offsets up to 200 mm / 180° are recovered in ≥ 95 % of trials | `tools/coarse_phantom.py` → §3 |
| R9 | Partial occlusion (~20 % of the region) changes the offset by ≤ 1 mm and raises no false alarm | `synthetic/occlusion` → §1 |

Real data (T-LESS, TUM, RealSense) is reported in §4–§8 without pass/fail limits: its ground
truth carries its own millimetre-level error, so it is used to show behaviour on real sensors,
not to prove sub-millimetre accuracy.

## Risks

| # | What could go wrong | Effect | Mitigation in the design | Check |
|---|---|---|---|---|
| H1 | Surface lacks shape in some direction (flat, cylindrical) and ICP slides | Confident but wrong offset | Eigenvalues of the ICP Hessian (rotations about the cloud centre, scaled by its radius); below threshold → UNCERTAIN | R5 |
| H2 | Camera is knocked or its mount sags | All offsets wrong by the same amount, looks like patient/object motion | Separate ICP on fixed background structures; drift → sticky CAMERA_MOVED until recalibration | R6 |
| H3 | Breathing or other deformation is absorbed into the rigid estimate | Offset follows breathing, false alarms | Breathing region excluded from the rigid fit and tracked separately | R7 |
| H4 | Something enters the view (hand, blanket, equipment) | Wrong matches pull the estimate | Robust Tukey weights with MAD scale, correspondence gates, inlier-ratio gate | R9 |
| H5 | Processing falls behind the camera | Decisions made on stale frames | Latest-frame-wins queue, latency logged per frame | R3 |
| H6 | Object starts far from the reference | ICP converges to a wrong local minimum | FPFH + RANSAC global registration at setup | R8 |
| H7 | Object leaves the reference view entirely | Tracking lost | Inlier gate → UNCERTAIN; retry from the reference pose so tracking re-acquires when it returns | TUM fr1/rpy, §6 |
| H8 | Reference region covers moving anatomy (breathing reaches outside the excluded box) | Rigid offset biased (1.6 mm at 6 mm chest rise in an early version of the phantom) | Documented: the excluded region must cover all moving anatomy; check rigid error with a breathing test before use | R7 |
