"""Synthetic industrial-layout geometry benchmark, not real image reconstruction."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .geometry import normalize_pixels, project, robust_essential, recover_pose, refine_pose, sampson_squared


def scene(seed=42, n_per_asset=45):
    rng = np.random.default_rng(seed)
    # Non-coplanar control points on three abstract equipment envelopes.
    centers = np.array([[-0.8, -0.5, 4.8], [0.8, 0.1, 5.7], [0.0, 0.65, 7.0]])
    extents = np.array([[0.7, 0.8, 0.9], [0.85, 0.65, 0.8], [0.5, 0.5, 1.1]])
    assets = []
    for center, extent in zip(centers, extents):
        p = rng.uniform(-0.5, 0.5, (n_per_asset, 3))
        axes = rng.integers(0, 3, n_per_asset)
        p[np.arange(n_per_asset), axes] = rng.choice([-0.5, 0.5], n_per_asset)
        assets.append(center+p*extent)
    X = np.concatenate(assets)
    K = np.array([[900., 0, 640], [0, 900., 360], [0, 0, 1.]])
    theta = np.deg2rad(8)
    R = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0],
                  [-np.sin(theta), 0, np.cos(theta)]])
    camera2 = np.array([0.85, 0.08, 0.04])
    t = -R @ camera2
    a, b = project(X, K), project(X, K, R, t)
    return X, K, R, t, a, b


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)), -1, 1))))


def run_case(noise_px, outlier_fraction, seed=42, iterations=2500):
    if noise_px < 0 or not 0 <= outlier_fraction < 0.5:
        raise ValueError("Noise must be nonnegative and outlier fraction must be in [0, 0.5)")
    X, K, Rtrue, ttrue, a, b = scene(seed)
    rng = np.random.default_rng(seed+1000)
    a += rng.normal(0, noise_px, a.shape)
    b += rng.normal(0, noise_px, b.shape)
    bad = rng.choice(len(X), round(outlier_fraction*len(X)), replace=False)
    b[bad] = rng.uniform([0, 0], [1280, 720], (len(bad), 2))
    clean = np.ones(len(X), dtype=bool)
    clean[bad] = False
    an, bn = normalize_pixels(a, K), normalize_pixels(b, K)
    E, mask = robust_essential(an, bn, threshold=2.5/900, iterations=iterations, seed=seed+2000)
    initial = recover_pose(E, an[mask], bn[mask])
    baseline_rotation = float(np.degrees(np.arccos(np.clip((np.trace(initial.R @ Rtrue.T)-1)/2, -1, 1))))
    baseline_ids = np.flatnonzero(mask)[initial.positive]
    baseline_points = initial.points[initial.positive]*np.linalg.norm(ttrue)
    baseline_error=float(np.median(np.linalg.norm(baseline_points[clean[baseline_ids]]-X[baseline_ids][clean[baseline_ids]],axis=1)))
    # Fit only the RANSAC consensus, then re-evaluate all correspondences.
    E = refine_pose(initial, an[mask], bn[mask], robust_scale=1/900)
    mask = sampson_squared(E, an, bn) < (2.5/900)**2
    pose = recover_pose(E, an[mask], bn[mask])
    ids = np.flatnonzero(mask)[pose.positive]
    estimate = pose.points[pose.positive]
    # Scale is not observable in two calibrated views. Only the simulation's known baseline
    # is used to express point error in the original scene units for this benchmark.
    scale = np.linalg.norm(ttrue)
    estimate *= scale
    metric_ids = clean[ids]
    truth = X[ids][metric_ids]
    reconstructed = estimate[metric_ids]
    error = np.linalg.norm(reconstructed-truth, axis=1)
    residual = np.vstack((project(estimate, K)-a[ids],
                          project(estimate, K, pose.R, pose.t*scale)-b[ids]))
    rotation = np.degrees(np.arccos(np.clip((np.trace(pose.R @ Rtrue.T)-1)/2, -1, 1)))
    metrics = dict(seed=seed, noise_px=noise_px, outlier_fraction=outlier_fraction,
                   baseline_rotation_error_deg=baseline_rotation, baseline_median_point_error_scene_units=baseline_error,
                   correspondences=len(X), injected_outliers=len(bad), inliers=int(mask.sum()),
                   precision=float((mask & clean).sum()/mask.sum()),
                   recall=float((mask & clean).sum()/clean.sum()),
                   positive_depth_points=len(ids), rotation_error_deg=float(rotation),
                   translation_direction_error_deg=angle(pose.t, ttrue),
                   median_point_error_scene_units=float(np.median(error)),
                   reprojection_rmse_px=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))))
    return metrics, X, estimate, ids


def write_svg(path, truth, estimate, ids):
    # Side-by-side plan and elevation orthographic point-cloud view, shared bounds.
    width, height = 900, 420
    allpoints = np.vstack([truth, estimate])
    content = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
               '<rect width="900" height="420" fill="#ffffff"/>',
               '<text x="30" y="34" font-size="21" font-family="sans-serif" fill="#17324a">Controlled two-view reconstruction</text>',
               '<text x="30" y="55" font-size="12" font-family="sans-serif" fill="#526677">Known simulated geometry vs estimated points (scale aligned using known baseline)</text>']
    for panel, dim, title in [(0, 0, "Plan: x–z"), (1, 1, "Elevation: y–z")]:
        left = 30+panel*445
        y0, w, h = 88, 410, 280
        p = allpoints[:, [dim, 2]]
        lo, hi = p.min(axis=0), p.max(axis=0)
        span = np.maximum(hi-lo, 1e-6)
        def xy(row):
            a, b = (row[[dim, 2]]-lo)/span
            return left+12+a*(w-24), y0+h-12-b*(h-24)
        content += [f'<text x="{left}" y="80" font-size="14" font-family="sans-serif">{title}</text>',
                    f'<rect x="{left}" y="{y0}" width="{w}" height="{h}" rx="7" fill="#f3f6f9" stroke="#cfdae3"/>']
        for point in truth:
            x,y=xy(point)
            content.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.3" fill="none" stroke="#8394a5" stroke-width="1.1"/>')
        for point in estimate:
            x,y=xy(point)
            content.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="#007e88" opacity=".8"/>')
    content += ['<circle cx="40" cy="391" r="4" fill="none" stroke="#8394a5"/><text x="52" y="395" font-size="12" font-family="sans-serif">Ground truth</text>',
                '<circle cx="175" cy="391" r="3" fill="#007e88"/><text x="187" y="395" font-size="12" font-family="sans-serif">Estimated (retained matches)</text></svg>']
    path.write_text("\n".join(content), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for noise in (0., 0.5, 1.0):
        for outliers in (0., 0.10, 0.20):
            for seed in (42, 43, 44):
                result, X, estimate, ids = run_case(noise, outliers, seed)
                records.append(result)
                if (noise, outliers, seed) == (0.5, 0.20, 42):
                    write_svg(args.out/"reconstruction.svg", X, estimate, ids)
    with (args.out/"metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer=csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = []
    for noise in (0., 0.5, 1.0):
        for outliers in (0., 0.10, 0.20):
            cases=[r for r in records if r["noise_px"]==noise and r["outlier_fraction"]==outliers]
            summary.append(dict(noise_px=noise, outlier_fraction=outliers, seeds=len(cases), **{
                key:float(np.median([r[key] for r in cases])) for key in
                ("precision","recall","baseline_rotation_error_deg","baseline_median_point_error_scene_units","rotation_error_deg","translation_direction_error_deg",
                 "median_point_error_scene_units","reprojection_rmse_px")}))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(f"Wrote {len(records)} runs to {args.out}")


if __name__ == "__main__":
    main()
