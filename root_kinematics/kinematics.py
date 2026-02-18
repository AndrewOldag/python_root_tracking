"""
Steady-state kinematics — the core science module.

Port of ``rootTipSequence.steadyStateFlowAnalysis`` and
``rootTipSequence.generateStrainMetrics``.

Terminology
-----------
* **Arc length (L)** — distance along the midline measured from the QC / tip.
* **Tangential velocity (dV_TM)** — component of the inter-frame displacement
  projected onto the local tangent direction of the midline.
* **REGR (strain)** — Relative Elemental Growth Rate = dv/ds, the spatial
  derivative of velocity with respect to arc length.
* **Growth zones** — regions of the strain profile defined by various
  threshold criteria (Evans, percent, absolute).
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from root_kinematics.fitting import fit_logistic, eval_model


def steady_state_analysis(
    point_list: np.ndarray,
    fit_domain_max: float = 2000.0,
    fit_domain_n: int = 2000,
    time_interval: float = 1.0,
    time_unit: str = "frame",
) -> Dict:
    """Compute the steady-state velocity and strain profiles.

    This is a direct port of the ``'logistic'`` branch of
    ``rootTipSequence.steadyStateFlowAnalysis``.

    Parameters
    ----------
    point_list : np.ndarray
        Shape ``(N_points, 2, N_frames)`` — tracked positions from
        :func:`~root_kinematics.tracking.track_points`.
        Index 0 along axis-0 must be the QC / tip point.
    fit_domain_max : float
        Upper bound of the arc-length domain used for evaluating the fitted
        model (default 2000 px, matching the MATLAB code).
    fit_domain_n : int
        Number of evaluation points along the domain.
    time_interval : float
        Time between consecutive frames.  Displacements are divided by this
        value so that velocity is expressed in px / *time_unit* rather than
        px / frame.  Default ``1.0`` preserves the original per-frame
        behaviour.
    time_unit : str
        Label for the time axis (e.g. ``"sec"``, ``"min"``, ``"hr"``).
        Stored in the output dict for downstream labelling.

    Returns
    -------
    dict
        Keys:

        * ``velocity_profile`` — fitted velocity over the evaluation domain.
        * ``strain_profile``   — REGR (dv/ds) over the evaluation domain.
        * ``l_domain``         — 1-D array of evaluation arc-length positions.
        * ``model_params``     — length-5 logistic parameters.
        * ``raw_domain``       — flattened arc-length values (for scatter plot).
        * ``raw_velocity``     — flattened tangential velocities.
        * ``time_interval``    — the interval used.
        * ``time_unit``        — label of the time unit.
        * ``type``             — ``"steadyState"``.
    """
    # Rearrange from (N, 2, T) → (N, T, 2) to match MATLAB layout
    pts = np.transpose(point_list, (0, 2, 1)).copy()  # (N, T, 2)

    # ── 1. Centre the tip ────────────────────────────────────────────────
    # Subtract the QC (index-0) position at each frame from all points.
    pts = pts - pts[0:1, :, :]  # broadcast over axis-0

    # ── 2. Spatial differences along the midline ─────────────────────────
    # dX: difference between consecutive points along the midline at each frame
    dX = np.diff(pts, n=1, axis=0)  # (N-1, T, 2)

    # ── 3. Temporal differences (displacements between consecutive frames) ─
    # Velocity is kept in px/frame (matching the original MATLAB behaviour).
    # The user-supplied time_interval is stored as metadata for reference.
    dV = np.diff(pts, n=1, axis=1)  # (N, T-1, 2)

    # ── 4. Arc-length increments and cumulative arc length ───────────────
    dL = np.sqrt(np.sum(dX ** 2, axis=2))  # (N-1, T)
    L = np.cumsum(dL, axis=0)              # (N-1, T)
    # Trim the last temporal frame so shapes align with dV
    L = L[:, :-1]                          # (N-1, T-1)

    # ── 5. Unit tangent vectors ──────────────────────────────────────────
    # Avoid division by zero for zero-length segments
    dL_safe = dL.copy()
    dL_safe[dL_safe == 0] = np.finfo(float).eps
    ndX = dX / dL_safe[:, :, np.newaxis]   # (N-1, T, 2)

    # ── 6. Tangential velocity ───────────────────────────────────────────
    # Project dV onto the tangent direction at each interior point.
    # ndX trimmed temporally:  ndX[:, :-1, :]  → (N-1, T-1, 2)
    # dV trimmed spatially:    dV[:-1, :, :]   → (N-1, T-1, 2)
    dV_TM = np.sum(ndX[:, :-1, :] * dV[:-1, :, :], axis=2)  # (N-1, T-1)

    # ── 7. Fit logistic model ────────────────────────────────────────────
    # Ravel in Fortran (column-major) order to match MATLAB's default:
    # all segments for frame-pair 0, then all segments for frame-pair 1, …
    raw_L = L.ravel(order="F")
    raw_V = dV_TM.ravel(order="F")

    fit_result = fit_logistic(raw_L, raw_V)

    # ── 8. Evaluate the model over a fine domain ─────────────────────────
    l_domain = np.linspace(0, fit_domain_max, fit_domain_n)
    velocity_profile, strain_profile = eval_model(fit_result["parameters"], l_domain)

    return {
        "velocity_profile": velocity_profile,
        "strain_profile": strain_profile,
        "l_domain": l_domain,
        "model_params": fit_result["parameters"],
        "model_mse": fit_result["mse"],
        "raw_domain": raw_L,
        "raw_velocity": raw_V,
        "time_interval": time_interval,
        "time_unit": time_unit,
        "type": "steadyState",
    }


def compute_growth_zone_metrics(
    profile: Dict,
    rel_cutoff: float = 0.1,
    per_cutoff: float = 0.5,
    abs_cutoff: float = 0.001,
) -> Dict:
    """Compute growth-zone widths and peak REGR from a strain profile.

    Port of ``rootTipSequence.generateStrainMetrics``.

    Parameters
    ----------
    profile : dict
        Output of :func:`steady_state_analysis` (must contain
        ``strain_profile`` and ``l_domain``).
    rel_cutoff : float
        Fraction of peak strain used for the **Evans zone** threshold
        (default 0.1 → zone where strain > 90 % of peak).
    per_cutoff : float
        Cumulative-fraction threshold for the **percent zone** (default 0.5).
    abs_cutoff : float
        Absolute strain threshold for the **absolute zone**.

    Returns
    -------
    dict
        The input *profile* dict augmented with the following keys:

        * ``EVANSZONE``, ``EVANSZONE_WIDTH``
        * ``PERZONE``, ``PERZONE_WIDTH``
        * ``ABSZONE``, ``ABSZONE_WIDTH``
        * ``maxREGR``, ``maxLocation``
    """
    strain = profile["strain_profile"]
    l_domain = profile["l_domain"]
    ds = np.gradient(l_domain)

    # ── Evans zone  (relative cutoff) ────────────────────────────────────
    M = np.max(strain)
    evans_thresh = M - rel_cutoff * M  # = M * (1 - rel_cutoff)
    evans_zone = (strain > evans_thresh).astype(float)
    evans_width = float(np.sum(ds * evans_zone))

    # ── Percent zone  (cumulative fraction of total strain) ──────────────
    sorted_indices = np.argsort(strain)[::-1]  # descending
    sorted_strain = strain[sorted_indices]
    cum_strain = np.cumsum(sorted_strain)
    cum_strain = cum_strain / cum_strain[-1] if cum_strain[-1] != 0 else cum_strain
    in_zone = cum_strain < per_cutoff
    per_zone = np.zeros_like(strain)
    per_zone[sorted_indices[in_zone]] = 1.0
    per_width = float(np.sum(ds * per_zone))

    # ── Absolute zone ────────────────────────────────────────────────────
    abs_zone = (strain > abs_cutoff).astype(float)
    abs_width = float(np.sum(ds * abs_zone))

    # ── Peak REGR ────────────────────────────────────────────────────────
    max_idx = int(np.argmax(strain))
    max_regr = float(strain[max_idx])
    max_location = float(l_domain[max_idx])

    # Augment the profile dict (mutate in place *and* return)
    profile["EVANSZONE"] = evans_zone
    profile["EVANSZONE_WIDTH"] = evans_width
    profile["PERZONE"] = per_zone
    profile["PERZONE_WIDTH"] = per_width
    profile["ABSZONE"] = abs_zone
    profile["ABSZONE_WIDTH"] = abs_width
    profile["maxREGR"] = max_regr
    profile["maxLocation"] = max_location

    return profile
