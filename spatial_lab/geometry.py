"""Calibrated two-view geometry. Coordinates are normalized unless noted."""
from dataclasses import dataclass
import numpy as np


def homogeneous(x):
    return np.column_stack((x, np.ones(len(x))))


def normalize_pixels(pixels, K):
    rays = np.linalg.solve(K, homogeneous(pixels).T).T
    return rays[:, :2] / rays[:, 2, None]


def hartley(points):
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=1).mean()
    if distance < 1e-12:
        raise ValueError("Degenerate point distribution")
    scale = np.sqrt(2) / distance
    T = np.array([[scale, 0, -scale*center[0]],
                  [0, scale, -scale*center[1]], [0, 0, 1]])
    return (T @ homogeneous(points).T).T[:, :2], T


def essential_matrix(a, b):
    """Normalized eight-point estimate with essential singular values enforced."""
    if len(a) < 8 or a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("At least eight paired 2D observations are needed")
    x, T1 = hartley(a)
    y, T2 = hartley(b)
    u, v = x.T
    r, s = y.T
    design = np.column_stack((r*u, r*v, r, s*u, s*v, s, u, v, np.ones(len(x))))
    if np.linalg.matrix_rank(design) < 8:
        raise ValueError("Degenerate correspondence sample")
    _, _, Vh = np.linalg.svd(design, full_matrices=len(design) < 9)
    E = T2.T @ Vh[-1].reshape(3, 3) @ T1
    U, S, Vh = np.linalg.svd(E)
    mean = S[:2].mean()
    E = U @ np.diag([mean, mean, 0]) @ Vh
    return E / np.linalg.norm(E)


def sampson_squared(E, a, b):
    x, y = homogeneous(a), homogeneous(b)
    Ex, Ety = x @ E.T, y @ E
    numerator = np.sum(y * Ex, axis=1)**2
    denominator = np.sum(Ex[:, :2]**2, axis=1) + np.sum(Ety[:, :2]**2, axis=1)
    return numerator / np.maximum(denominator, 1e-15)


def robust_essential(a, b, threshold, iterations=2500, seed=7):
    """RANSAC with a fixed seed; threshold is a normalized image distance."""
    if threshold <= 0 or iterations < 1:
        raise ValueError("Positive threshold and iteration count required")
    if len(a) < 8 or a.shape != b.shape:
        raise ValueError("Eight or more paired observations required")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iterations):
        sample = rng.choice(len(a), 8, replace=False)
        try:
            E = essential_matrix(a[sample], b[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue
        error = sampson_squared(E, a, b)
        mask = error < threshold**2
        score = (int(mask.sum()), -float(np.median(error[mask])) if mask.any() else -np.inf)
        if best is None or score > best[0]:
            best = (score, E, mask)
    if best is None or best[0][0] < 8:
        raise RuntimeError("No valid epipolar model")
    _, E, mask = best
    # Retain the best consensus if refitting reduces it.
    for _ in range(3):
        try:
            candidate = essential_matrix(a[mask], b[mask])
        except (ValueError, np.linalg.LinAlgError):
            break
        new_mask = sampson_squared(candidate, a, b) < threshold**2
        if new_mask.sum() < mask.sum():
            break
        stable = np.array_equal(mask, new_mask)
        E, mask = candidate, new_mask
        if stable:
            break
    return E, mask


def triangulate(a, b, R, t):
    P1 = np.column_stack((np.eye(3), np.zeros(3)))
    P2 = np.column_stack((R, t))
    A = np.stack((a[:, 0, None]*P1[2]-P1[0], a[:, 1, None]*P1[2]-P1[1],
                  b[:, 0, None]*P2[2]-P2[0], b[:, 1, None]*P2[2]-P2[1]), axis=1)
    _, _, Vh = np.linalg.svd(A)
    Xh = Vh[:, -1]
    X = np.full((len(Xh), 3), np.nan)
    finite = np.abs(Xh[:, 3]) > 1e-12
    X[finite] = Xh[finite, :3] / Xh[finite, 3, None]
    return X


@dataclass
class Pose:
    R: np.ndarray
    t: np.ndarray
    points: np.ndarray
    positive: np.ndarray


def recover_pose(E, a, b):
    """Choose one of four decompositions by positive depth in both cameras."""
    U, _, Vh = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vh) < 0:
        Vh[-1, :] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    poses = []
    for R in (U @ W @ Vh, U @ W.T @ Vh):
        for t in (U[:, 2], -U[:, 2]):
            X = triangulate(a, b, R, t)
            depth2 = (X @ R.T + t)[:, 2]
            good = np.isfinite(X).all(axis=1) & (X[:, 2] > 0) & (depth2 > 0)
            poses.append(Pose(R, t, X, good))
    pose = max(poses, key=lambda p: p.positive.sum())
    if pose.positive.sum() <= len(a)/2:
        raise RuntimeError("Pose ambiguous: insufficient positive depths")
    return pose


def project(X, K, R=None, t=None):
    R = np.eye(3) if R is None else R
    t = np.zeros(3) if t is None else t
    q = (X @ R.T + t) @ K.T
    return q[:, :2] / q[:, 2, None]


def refine_pose(initial, a, b, robust_scale):
    """Refine the five observable pose degrees of freedom (translation scale fixed)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    x, y = homogeneous(a), homogeneous(b)
    # A two-dimensional tangent basis avoids a redundant translation magnitude.
    _, _, Vh = np.linalg.svd(initial.t.reshape(1, 3))
    basis = Vh[1:].T

    def unpack(parameters):
        R = Rotation.from_rotvec(parameters[:3]).as_matrix()
        t = initial.t + basis @ parameters[3:]
        t /= np.linalg.norm(t)
        return R,t

    def residual(parameters):
        R,t=unpack(parameters)
        tx,ty,tz=t
        E=np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]]) @ R
        Ex, Ety = x @ E.T, y @ E
        return np.sum(y*Ex,axis=1)/np.sqrt(np.maximum(
            np.sum(Ex[:,:2]**2,axis=1)+np.sum(Ety[:,:2]**2,axis=1),1e-15))

    guess=np.r_[Rotation.from_matrix(initial.R).as_rotvec(),0.,0.]
    result=least_squares(residual,guess,loss="soft_l1",f_scale=robust_scale,max_nfev=200)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError("Pose refinement did not converge")
    R,t=unpack(result.x)
    tx,ty,tz=t
    E=np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]]) @ R
    return E
