"""
Logistic velocity model fitting — port of ``logisticFit.m`` and ``veloc_SPEC``.

A 5-parameter generalised logistic is fitted to velocity-vs-arc-length data
via grid search over initial conditions followed by ``scipy.optimize.curve_fit``.
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import curve_fit


# ── logistic model ───────────────────────────────────────────────────────────

def veloc_spec(
    x: np.ndarray,
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
) -> np.ndarray:
    """Five-parameter generalised logistic velocity function.

    .. math::

        v(x) = a + \\frac{b - a}{\\bigl(1 + \\exp(-c\\,(x - e))\\bigr)^{1/d}}

    Parameters
    ----------
    x : array_like
        Arc-length positions.
    a : float
        Lower asymptote (velocity near the tip).
    b : float
        Upper asymptote (maximum / mature velocity).
    c : float
        Growth rate (steepness of the transition).
    d : float
        Shape exponent (controls asymmetry; d = 1 gives the standard logistic).
    e : float
        Inflection-point location along the arc-length axis.

    Returns
    -------
    np.ndarray
        Predicted velocity at each position *x*.
    """
    x = np.asarray(x, dtype=np.float64)
    # Clip the exponent to avoid overflow in exp()
    arg = np.clip(-c * (x - e), -500, 500)
    return a + (b - a) / (1.0 + np.exp(arg)) ** (1.0 / d)


# ── fitting routine ─────────────────────────────────────────────────────────

def fit_logistic(x_data: np.ndarray, y_data: np.ndarray) -> Dict:
    """Fit :func:`veloc_spec` to (arc-length, velocity) data.

    A coarse grid search over initial ``c`` (rate) and ``d`` (shape) values is
    performed first; the best result from all grid combinations is kept.  This
    mirrors the sweep logic in ``logisticFit.m``.

    Parameters
    ----------
    x_data, y_data : np.ndarray
        1-D arrays of arc-length positions and corresponding tangential
        velocities.

    Returns
    -------
    dict
        ``"parameters"`` — length-5 array [a, b, c, d, e].
        ``"mse"``        — mean squared error of the best fit.
    """
    x_data = np.asarray(x_data, dtype=np.float64).ravel()
    y_data = np.asarray(y_data, dtype=np.float64).ravel()

    # Remove NaN / Inf pairs
    mask = np.isfinite(x_data) & np.isfinite(y_data)
    x_data = x_data[mask]
    y_data = y_data[mask]

    if len(x_data) < 5:
        raise ValueError("Not enough valid data points for logistic fitting.")

    # Initial-guess grid  (matches MATLAB sweep)
    c_grid = np.linspace(0.001, 0.01, 3)
    d_grid = np.linspace(0.5, 8, 3)

    y_sorted = np.sort(y_data)
    v_max = float(np.mean(y_sorted[-3:])) if len(y_sorted) >= 3 else float(y_data.max())
    a_init = float(np.mean(y_data))
    e_init = float(np.mean(x_data))

    best_params = None
    best_mse = np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for ci in c_grid:
            for di in d_grid:
                p0 = [a_init, v_max, ci, di, e_init]
                try:
                    popt, _ = curve_fit(
                        veloc_spec,
                        x_data,
                        y_data,
                        p0=p0,
                        maxfev=10000,
                        method="lm",
                    )
                    # Reject complex or NaN parameters
                    if np.any(np.isnan(popt)) or np.any(np.isinf(popt)):
                        continue
                    residuals = y_data - veloc_spec(x_data, *popt)
                    mse = float(np.mean(residuals ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_params = popt
                except Exception:
                    continue

    if best_params is None:
        raise RuntimeError(
            "Logistic fit failed for all initial-guess combinations."
        )

    return {"parameters": best_params, "mse": best_mse}


# ── model evaluation ─────────────────────────────────────────────────────────

def eval_model(
    params: np.ndarray,
    domain: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate the fitted logistic model and compute the REGR (strain).

    Parameters
    ----------
    params : array_like
        Length-5 parameter vector [a, b, c, d, e].
    domain : np.ndarray
        1-D array of arc-length positions at which to evaluate.

    Returns
    -------
    velocity : np.ndarray
        Predicted velocity at each domain position.
    strain : np.ndarray
        REGR = dv/ds  (numerical gradient of velocity w.r.t. arc length).
    """
    params = np.asarray(params, dtype=np.float64)
    domain = np.asarray(domain, dtype=np.float64)

    velocity = veloc_spec(domain, *params)

    # Strain = dv/ds  (MATLAB: gradient(Y) .* gradient(Domain).^-1)
    dv = np.gradient(velocity)
    ds = np.gradient(domain)
    # Avoid division by zero
    ds[ds == 0] = np.finfo(float).eps
    strain = dv / ds

    return velocity, strain
