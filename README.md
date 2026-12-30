# Industrial Spatial Intelligence Lab

A reproducible engineering investigation into camera geometry, sparse 3D reconstruction, resource-efficient Gaussian Splatting and semantic scene understanding for industrial environments.

**Current status: Phase 1A verified on synthetic correspondences; Phase 1B COLMAP integration prepared, awaiting the first real-photo run.** Gaussian Splatting, object detection, semantic fusion and Unity/XR integration are future milestones, not implemented features.

## Why this project?

Industrial spatial intelligence requires more than visually convincing rendering: camera registration, reconstruction quality, compute requirements and downstream usability should be measured. This lab separates known-geometry validation from real-world capture to avoid treating low reprojection error as proof of geometric accuracy.

## Phase 1A — Controlled two-view benchmark

- 135 non-coplanar control points on three abstract equipment envelopes, projected into two calibrated virtual cameras.
- Normalized eight-point essential matrix estimation, Sampson-distance RANSAC, camera pose recovery by cheirality and DLT triangulation.
- Robust nonlinear pose refinement using SciPy, initialized from the RANSAC consensus.
- Nine combinations of independent zero-mean image coordinate noise (0, 0.5, 1 pixel standard deviation) and injected incorrect correspondences (0%, 10%, 20%), each with three deterministic scene seeds (27 runs).
- RANSAC threshold 2.5/900 in normalized camera coordinates, fixed 2,500 iterations. False matches are uniformly sampled image positions. No ground-truth labels are used for estimation.
- Known camera baseline is used **only for evaluation** of position error in scene units. Absolute scene scale is not observable from two monocular images alone.

![Synthetic two-view reconstruction: plan and elevation](examples/reconstruction.svg)

The figure is an orthographic comparison of simulated true and recovered points (axes scaled independently for display, not a dimensioned engineering drawing). This is not a reconstruction from photographs or an actual factory scan.

### Reference results (medians of three seeds per condition)

| Noise (px) | False matches | Inlier precision | Inlier recall | Rotation, initial | Rotation, refined | Translation direction | Reprojection RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0% | 100% | 100% | 1.14° | 0.28° | 0.22° | 0.35 px |
| 0.5 | 20% | 99.1% | 100% | 2.46° | 0.59° | 0.65° | 0.34 px |
| 1.0 | 20% | 100% | 98.1% | 4.68° | 1.46° | 4.15° | 0.70 px |

Full per-run results: [metrics.csv](examples/metrics.csv); grouped results: [summary.json](examples/summary.json).

These numbers describe a small synthetic benchmark only. Precision and recall concern injected wrong correspondences, not detections in photographs. Rotation and translation direction are estimated relative to known simulated camera poses. Reprojection error uses retained positive-depth points and does not establish dimensional accuracy. The initial and refined models can retain different points. At 1 px noise and 20% false matches, rotation remains imperfect and translation direction error is material despite low reprojection error. Additional scene geometries, lens distortion, repeated texture, occlusion, varying baselines, true image feature detection and independent data are needed.

## Reproduce the baseline (CPU, no GPU or external dataset)

Reference run: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Python 3.11 or 3.12 recommended. From the repository directory on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m spatial_lab.benchmark --out outputs/benchmark
```

On Linux/macOS, substitute `python3.11` for `py -3.11` and `.venv/bin/python` for the environment interpreter.

## Phase 1B — Real images with COLMAP (prepared, not yet run)

Use a static tabletop scene with textured objects you own or have permission to photograph: e.g., a small model or de-energized electronic components. Take 30–60 overlapping JPEG photos from different angles and heights, using one camera and fixed zoom. Avoid people, private information, shiny/transparent surfaces, and changing objects or lighting. Keep images local under `data/scene/images/` (flat directory; JPEG/PNG only). No personal or industrial/client images are included in this repository.

Install [COLMAP](https://colmap.github.io/install.html) separately and ensure its executable is reachable. The wrapper runs feature extraction, exhaustive matching, sparse mapping and TXT conversion, with CPU feature/matching flags chosen from installed command help. It keeps logs, all models and metrics; the most registered images determines the selected model (point count breaks ties). For example:

```powershell
.\.venv\Scripts\python.exe -m spatial_lab.colmap_pipeline --images data/scene/images --out outputs/scene_sfm
```

If COLMAP is not on PATH, set `--colmap` to the actual executable path. The destination must be new (never overwrites previous results).

Report registration fraction, number of 3D points and point reprojection error. Inspect camera trajectory and cloud visually; a scale reference is needed for dimensional evaluation. COLMAP is not installed in the reference test environment: parser and validation tests pass, actual feature extraction and mapping remain unverified.

## Roadmap

| Milestone | Status |
|---|---|
| Calibrated two-view synthetic benchmark | Implemented and tested |
| Real-photo COLMAP run and registration diagnostics | Integration prepared; real run pending |
| Gaussian Splatting and novel-view evaluation | Planned; target RTX 2070 (8 GB VRAM), small scene |
| Object recognition and 3D semantic integration | Planned |
| Interactive viewer and Unity/XR demonstration | Planned |

GPU experiments will record image resolution, training settings, peak VRAM, runtime and held-out view quality. No GPU training results are reported yet.

## References

- Hartley, R. and Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2nd edition.
- [COLMAP documentation](https://colmap.github.io/)
- [Nerfstudio Splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html) (planned)
