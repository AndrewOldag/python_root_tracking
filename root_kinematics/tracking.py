"""
Affine patch tracking — port of ``minikini.m`` and its inner ``TR`` function.

Each midline point is tracked from frame to frame by iteratively estimating a
2-D affine warp that best registers a small image patch (disk) between the two
frames.  This is essentially a Lucas-Kanade tracker with a 6-DOF affine model.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.ndimage import map_coordinates

from root_kinematics.domain import create_disk_domain


# ── public API ───────────────────────────────────────────────────────────────

def track_points(
    images: np.ndarray,
    initial_points: np.ndarray,
    disk_radius: int = 28,
    threshold: float = 10.0,
    n_angular: int = 200,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Track *initial_points* through every consecutive frame pair.

    Parameters
    ----------
    images : np.ndarray
        (T, H, W) grayscale image stack, float64 in [0, 1].
    initial_points : np.ndarray
        (N, 2) array of starting positions — each row is (row, col).
    disk_radius : int
        Radius of the sampling disk around each point.
    threshold : float
        Points whose column coordinate is <= *threshold* pixels from the left
        edge are not tracked (mirroring the MATLAB ``TH`` guard).
    n_angular : int
        Angular resolution of the disk domain (passed to
        :func:`create_disk_domain`).
    progress_callback : callable, optional
        ``progress_callback(frame_idx, total_frames)`` — called after each
        frame is processed so a GUI can update its progress bar.

    Returns
    -------
    np.ndarray
        Shape (N, 2, T) — tracked positions for every point at every frame.
    """
    n_frames = images.shape[0]
    n_points = initial_points.shape[0]

    # Allocate output  (N_points, 2, T)
    point_list = np.zeros((n_points, 2, n_frames))
    point_list[:, :, 0] = initial_points

    # Build the sampling domain once
    domain = create_disk_domain(disk_radius, n_angular)  # (M, 2)

    buffer = 20
    clip_radius = disk_radius + buffer
    tol = 1e-6

    for t in range(n_frames - 1):
        I = images[t]
        G = images[t + 1]

        for pt in range(n_points):
            pos = point_list[pt, :, t]  # (row, col)

            if pos[1] > threshold:
                displacement = _affine_patch_match(
                    I, G, pos, clip_radius, domain, tol
                )
            else:
                displacement = np.array([0.0, 0.0])

            # MATLAB: pointList(pt,:,t+1) = pointList(pt,:,t) + fliplr(T(end-1:end))
            # T is [a11, a12, a21, a22, ty, tx] — last two are translation.
            # fliplr swaps (ty, tx) → (tx, ty), but our convention already
            # returns (drow, dcol).
            point_list[pt, :, t + 1] = pos + displacement

        if progress_callback is not None:
            progress_callback(t + 1, n_frames - 1)

    return point_list


# ── inner tracker (port of the MATLAB ``TR`` sub-function) ───────────────────

def _affine_patch_match(
    I: np.ndarray,
    G: np.ndarray,
    point: np.ndarray,
    radius: int,
    domain: np.ndarray,
    tol: float = 1e-6,
) -> np.ndarray:
    """Estimate the displacement of *point* from frame *I* to frame *G*.

    Uses an iterative affine Lucas-Kanade scheme inside a clipped patch.

    Parameters
    ----------
    I, G : np.ndarray
        Two consecutive grayscale frames (H, W).
    point : np.ndarray
        (row, col) position of the point in frame *I*.
    radius : int
        Half-size of the clipping window around the point.
    domain : np.ndarray
        (M, 2) disk sample offsets (row_offset, col_offset).
    tol : float
        Convergence threshold on parameter update norm.

    Returns
    -------
    np.ndarray
        (drow, dcol) displacement of the point.
    """
    r, c = point

    # ── 1. Clip image patches around the point ──────────────────────────
    row_range = np.arange(r - radius, r + radius + 1)
    col_range = np.arange(c - radius, c + radius + 1)
    grid_r, grid_c = np.meshgrid(row_range, col_range, indexing="ij")

    I_patch = map_coordinates(I, [grid_r.ravel(), grid_c.ravel()], order=1, mode="nearest").reshape(grid_r.shape)
    G_patch = map_coordinates(G, [grid_r.ravel(), grid_c.ravel()], order=1, mode="nearest").reshape(grid_r.shape)

    # ── 2. Gradient of reference patch ───────────────────────────────────
    D1, D2 = np.gradient(I_patch)  # row-gradient, col-gradient

    # ── 3. Sample at domain points (offset from patch centre) ────────────
    centre = radius  # centre index within the patch
    sample_r = domain[:, 0] + centre
    sample_c = domain[:, 1] + centre

    Ii = map_coordinates(I_patch, [sample_r, sample_c], order=1, mode="nearest")
    D1i = map_coordinates(D1, [sample_r, sample_c], order=1, mode="nearest")
    D2i = map_coordinates(D2, [sample_r, sample_c], order=1, mode="nearest")

    X = domain.copy()  # (M, 2)  — offsets (dy, dx) from centre

    # ── 4. Iterative affine solve ────────────────────────────────────────
    # Affine parameters stored as T = [a11, a12, tx, a21, a22, ty]
    # reshaped (row-major) to a 2×3 matrix:
    #   [[a11, a12, tx],
    #    [a21, a22, ty]]
    #
    # Warp model:
    #   row' = a11 * dy + a12 * dx + tx   (tx = row translation)
    #   col' = a21 * dy + a22 * dx + ty   (ty = col translation)
    #
    # Jacobian columns must match T ordering:
    #   [∂/∂a11, ∂/∂a12, ∂/∂tx, ∂/∂a21, ∂/∂a22, ∂/∂ty]
    # = [D1i*dy, D1i*dx, D1i,   D2i*dy, D2i*dx, D2i   ]
    #
    # where D1i = ∂I/∂row, D2i = ∂I/∂col, dy = X[:,0], dx = X[:,1].

    T = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])  # identity + zero translation

    norms = []
    max_iter = 50
    for iteration in range(max_iter):
        TR = T.reshape(2, 3)
        # Warp the domain:  Xt = TR * [X, 1]^T
        ones = np.ones((X.shape[0], 1))
        Xh = np.hstack([X, ones])  # (M, 3)
        Xt = (TR @ Xh.T).T  # (M, 2)

        # Sample warped positions in G patch
        Gi = map_coordinates(
            G_patch,
            [Xt[:, 0] + centre, Xt[:, 1] + centre],
            order=1,
            mode="nearest",
        )

        # Build the Jacobian matrix  Mi  (M, 6)
        # Columns match T = [a11, a12, tx, a21, a22, ty] directly.
        dy = X[:, 0]  # row offsets
        dx = X[:, 1]  # col offsets
        Mi = np.column_stack([
            D1i * dy,  # ∂/∂a11
            D1i * dx,  # ∂/∂a12
            D1i,       # ∂/∂tx  (row translation)
            D2i * dy,  # ∂/∂a21
            D2i * dx,  # ∂/∂a22
            D2i,       # ∂/∂ty  (col translation)
        ])

        # Solve  Mi * dT = (Ii - Gi)
        residual = Ii - Gi
        dT, *_ = np.linalg.lstsq(Mi, residual, rcond=None)

        # No reordering needed — Jacobian columns already match T layout.
        T = T + dT

        current_norm = np.linalg.norm(residual)
        norms.append(current_norm)

        # Convergence checks
        if np.linalg.norm(dT) <= tol:
            break
        if len(norms) >= 2 and norms[-1] >= norms[-2]:
            # Norm stopped decreasing → revert last step and stop
            T = T - dT
            break

    # The translation components give the displacement.
    # T = [a11, a12, tx, a21, a22, ty]
    #   tx = T[2] = row translation (drow)
    #   ty = T[5] = col translation (dcol)
    drow = T[2]
    dcol = T[5]

    return np.array([drow, dcol])
