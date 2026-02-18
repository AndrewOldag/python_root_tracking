"""
Visualisation — steady-state velocity / strain profile plots.

Port of ``rootTipSequence.plot_steadyStateKinematicsProfile``.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_steady_state_profile(profile: Dict) -> Figure:
    """Create a dual-axis plot of velocity and strain with growth-zone overlays.

    Parameters
    ----------
    profile : dict
        Output of :func:`~root_kinematics.kinematics.steady_state_analysis`
        after being augmented by
        :func:`~root_kinematics.kinematics.compute_growth_zone_metrics`.

    Returns
    -------
    matplotlib.figure.Figure
        The completed figure (not yet shown — call ``plt.show()`` or embed in
        a GUI as needed).
    """
    l_domain = profile["l_domain"]
    velocity = profile["velocity_profile"]
    strain = profile["strain_profile"]
    time_unit = profile.get("time_unit", "frame")

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # ── Raw data scatter ─────────────────────────────────────────────────
    ax1.plot(
        profile["raw_domain"],
        profile["raw_velocity"],
        ".",
        color="steelblue",
        alpha=0.3,
        markersize=2,
        label="Raw velocity",
    )

    # ── Fitted velocity (left axis) ──────────────────────────────────────
    ax1.plot(l_domain, velocity, color="red", linewidth=1.5, label="Velocity fit")
    ax1.set_xlabel("Along Root (px)")
    time_interval = profile.get("time_interval", 1.0)
    if time_interval != 1.0:
        ax1.set_ylabel(f"Velocity (px / frame  [{time_interval} {time_unit}/frame])", color="red")
    else:
        ax1.set_ylabel("Velocity (px / frame)", color="red")
    ax1.tick_params(axis="y", labelcolor="red")

    # Sensible y-limits — scale with the data, not hardcoded values
    growth_rate = float(np.mean(velocity[-10:])) if len(velocity) >= 10 else float(velocity.max())
    vel_range = max(abs(growth_rate), abs(float(velocity.min())), 1e-9)
    ax1.set_ylim(-0.1 * vel_range, 2.0 * growth_rate)
    ax1.set_xlim(0, l_domain[-1])

    # ── Strain / REGR (right axis) ───────────────────────────────────────
    ax2 = ax1.twinx()
    ax2.plot(l_domain, strain, color="black", linewidth=1.0, label="REGR (strain)")
    ax2.set_ylabel("Strain (REGR, 1 / frame)", color="black")
    ax2.tick_params(axis="y", labelcolor="black")

    max_strain = float(np.max(strain)) if np.max(strain) > 0 else 1.0
    ax2.set_ylim(0, max_strain * 1.2)

    # ── Growth-zone overlays (shaded bands) ──────────────────────────────
    _overlay_zone(ax2, l_domain, profile, "EVANSZONE", "red", "Evans zone", max_strain)
    _overlay_zone(ax2, l_domain, profile, "PERZONE", "cyan", "Percent zone", max_strain)
    _overlay_zone(ax2, l_domain, profile, "ABSZONE", "gold", "Absolute zone", max_strain)

    # ── Title ────────────────────────────────────────────────────────────
    parts = []
    if "PERZONE_WIDTH" in profile:
        parts.append(f"Percent zone: {profile['PERZONE_WIDTH']:.0f} px")
    if "EVANSZONE_WIDTH" in profile:
        parts.append(f"Evans zone: {profile['EVANSZONE_WIDTH']:.0f} px")
    if "ABSZONE_WIDTH" in profile:
        parts.append(f"Abs zone: {profile['ABSZONE_WIDTH']:.0f} px")
    ax1.set_title("  |  ".join(parts) if parts else "Steady-State Kinematics")

    fig.tight_layout()
    return fig


# ── helper ───────────────────────────────────────────────────────────────────

def _overlay_zone(
    ax,
    l_domain: np.ndarray,
    profile: Dict,
    key: str,
    colour: str,
    label: str,
    max_strain: float,
) -> None:
    """Draw a translucent filled band where a zone mask is active."""
    if key not in profile:
        return
    zone = profile[key]
    ax.fill_between(
        l_domain,
        0,
        max_strain * zone,
        color=colour,
        alpha=0.15,
        label=label,
    )
