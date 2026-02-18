"""
Pipeline orchestrator — ties tracking, kinematics, metrics, and I/O together.

Equivalent of ``straightKinematics_main.m``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Optional, Union

import numpy as np

from root_kinematics.image_io import load_image_stack, load_image_folder, load_from_array
from root_kinematics.tracking import track_points
from root_kinematics.kinematics import steady_state_analysis, compute_growth_zone_metrics
from root_kinematics.plotting import plot_steady_state_profile


def run_steady_state_kinematics(
    images: Union[np.ndarray, str, Path],
    initial_points: np.ndarray,
    disk_radius: int = 28,
    threshold: float = 10.0,
    rel_cutoff: float = 0.1,
    per_cutoff: float = 0.5,
    abs_cutoff: float = 0.001,
    fit_domain_max: float = 2000.0,
    fit_domain_n: int = 2000,
    time_interval: float = 1.0,
    time_unit: str = "frame",
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> Dict:
    """Run the full steady-state kinematics pipeline.

    Parameters
    ----------
    images : np.ndarray or str/Path
        Either a pre-loaded (T, H, W) image stack or a file path to a
        multi-frame TIFF / ``.npy`` file.
    initial_points : np.ndarray
        (N, 2) initial midline positions — row 0 must be the QC / tip.
    disk_radius : int
        Radius of the sampling disk for tracking.
    threshold : float
        Edge-distance guard for tracking.
    rel_cutoff, per_cutoff, abs_cutoff : float
        Cutoffs passed to :func:`compute_growth_zone_metrics`.
    fit_domain_max : float
        Upper arc-length bound for the evaluation domain.
    fit_domain_n : int
        Number of evaluation points.
    time_interval : float
        Time between consecutive frames (in the units given by *time_unit*).
        A value of ``1.0`` with ``time_unit="frame"`` preserves the original
        displacement-per-frame behaviour.
    time_unit : str
        Label for the time axis (e.g. ``"sec"``, ``"min"``, ``"hr"``).
        Used only for labelling outputs.
    progress_callback : callable, optional
        ``progress_callback(stage, current, total)`` where *stage* is one of
        ``"tracking"``, ``"analysis"``, ``"metrics"``.

    Returns
    -------
    dict
        Profile dictionary with velocity / strain profiles, zone metrics,
        raw data, and model parameters.
    """
    # ── 1. Load images if a path was given ───────────────────────────────
    if isinstance(images, (str, Path)):
        p = Path(images)
        if p.is_dir():
            img_stack = load_image_folder(p)
        elif p.suffix in (".npy",):
            img_stack = load_from_array(p)
        else:
            img_stack = load_image_stack(p)
    else:
        img_stack = load_from_array(images)

    # ── 2. Track points ──────────────────────────────────────────────────
    def _track_cb(frame, total):
        if progress_callback:
            progress_callback("tracking", frame, total)

    point_list = track_points(
        img_stack,
        initial_points,
        disk_radius=disk_radius,
        threshold=threshold,
        progress_callback=_track_cb,
    )

    if progress_callback:
        progress_callback("analysis", 0, 1)

    # ── 3. Steady-state analysis ─────────────────────────────────────────
    profile = steady_state_analysis(
        point_list,
        fit_domain_max=fit_domain_max,
        fit_domain_n=fit_domain_n,
        time_interval=time_interval,
        time_unit=time_unit,
    )

    if progress_callback:
        progress_callback("metrics", 0, 1)

    # ── 4. Growth-zone metrics ───────────────────────────────────────────
    profile = compute_growth_zone_metrics(
        profile,
        rel_cutoff=rel_cutoff,
        per_cutoff=per_cutoff,
        abs_cutoff=abs_cutoff,
    )

    # Store the tracked point list for potential later use
    profile["point_list"] = point_list

    if progress_callback:
        progress_callback("done", 1, 1)

    return profile


def save_results(profile: Dict, output_dir: Union[str, Path]) -> None:
    """Save the kinematics profile to CSV files and a plot image.

    The output files mirror what the MATLAB code produces via
    ``rootTipSequence.save_steadyStateKinematicsProfile``.

    Parameters
    ----------
    profile : dict
        Profile dictionary from :func:`run_steady_state_kinematics`.
    output_dir : str or Path
        Directory in which to write the output files.  Created if it does not
        exist.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Use short decimal format matching MATLAB's csvwrite output (no header).
    _fmt5 = "%.5g"   # ≈ 5 significant figures, like MATLAB default

    # ── Raw data ─────────────────────────────────────────────────────────
    np.savetxt(
        out / "rawData.csv",
        np.column_stack([profile["raw_domain"], profile["raw_velocity"]]),
        delimiter=",",
        fmt=_fmt5,
    )

    # ── Fitted profiles ──────────────────────────────────────────────────
    np.savetxt(
        out / "fitData.csv",
        np.column_stack([
            profile["l_domain"],
            profile["velocity_profile"],
            profile["strain_profile"],
        ]),
        delimiter=",",
        fmt=_fmt5,
    )

    # ── Scalar metrics ───────────────────────────────────────────────────
    _save_scalar(out / "REGR_peak_location.csv", profile.get("maxLocation"))
    _save_scalar(out / "REGR_peak_value.csv", profile.get("maxREGR"))
    _save_scalar(out / "EVANS_zone_width.csv", profile.get("EVANSZONE_WIDTH"))
    _save_scalar(out / "PERCENT_zone_width.csv", profile.get("PERZONE_WIDTH"))
    _save_scalar(out / "ABS_zone_width.csv", profile.get("ABSZONE_WIDTH"))

    # ── Zone masks ───────────────────────────────────────────────────────
    for key, fname in [
        ("EVANSZONE", "EVANS_zone.csv"),
        ("PERZONE", "PERCENT_zone.csv"),
        ("ABSZONE", "ABS_zone.csv"),
    ]:
        if key in profile:
            np.savetxt(out / fname, profile[key], delimiter=",", fmt=_fmt5)

    # ── Tracked coordinates ──────────────────────────────────────────────
    if "point_list" in profile:
        pl = profile["point_list"]  # (N, 2, T)
        # Flatten to (T, N*2) — pairs of (row, col) per point
        T = pl.shape[2]
        flat = pl.transpose(2, 0, 1).reshape(T, -1)  # (T, N*2)
        np.savetxt(out / "xyCoord.csv", flat, delimiter=",", fmt=_fmt5)

    # ── Time-interval metadata ────────────────────────────────────────────
    ti = profile.get("time_interval", 1.0)
    tu = profile.get("time_unit", "frame")
    with open(out / "time_interval.csv", "w") as fh:
        fh.write("time_interval,time_unit\n")
        fh.write(f"{ti},{tu}\n")

    # ── Plot ─────────────────────────────────────────────────────────────
    fig = plot_steady_state_profile(profile)
    fig.savefig(out / "REGR.png", dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


# ── helpers ──────────────────────────────────────────────────────────────────

def _save_scalar(path: Path, value) -> None:
    if value is not None:
        np.savetxt(path, [value], delimiter=",", fmt="%.5g")
