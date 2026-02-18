"""
Domain generation — create disk-shaped sampling domains for patch tracking.

Port of ``createDomain.m``, ``genDomains.m``, and ``myGrid.m``.
"""

from __future__ import annotations

import numpy as np


def create_disk_domain(radius: int, n_angular: int = 200) -> np.ndarray:
    """Generate sample points inside a disk of the given *radius*.

    The MATLAB code builds an ``ndgrid`` over radial [0, radius] and angular
    [-pi, pi] axes, then maps to Cartesian via (r cos θ, r sin θ).

    Parameters
    ----------
    radius : int
        Radius of the disk (in pixels).
    n_angular : int, optional
        Number of angular samples (default 200, matching MATLAB).

    Returns
    -------
    np.ndarray
        Shape (N, 2) — each row is (dy, dx) relative to the centre of the
        disk.  Column 0 is the row-offset and column 1 is the column-offset.
    """
    # Radial samples: 0 … radius  with (radius + 1) points
    r_vals = np.linspace(0, radius, radius + 1)
    # Angular samples: -pi … pi
    theta_vals = np.linspace(-np.pi, np.pi, n_angular)

    # ndgrid (MATLAB-style ij indexing)
    R, Theta = np.meshgrid(r_vals, theta_vals, indexing="ij")

    # Cartesian
    dy = (R * np.cos(Theta)).ravel()
    dx = (R * np.sin(Theta)).ravel()

    return np.column_stack([dy, dx])
