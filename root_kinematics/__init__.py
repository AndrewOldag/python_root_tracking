"""
Root Kinematics — Python port of PatchTrack steady-state kinematics.

Provides point tracking along plant root midlines, logistic velocity fitting,
REGR (relative elemental growth rate / strain) computation, and growth-zone
analysis.

Quick start
-----------
Launch the GUI::

    python main.py

Or use the programmatic API::

    from root_kinematics.pipeline import run_steady_state_kinematics, save_results
    from root_kinematics.image_io import load_image_stack
"""

from root_kinematics.image_io import load_image_stack, load_image_folder, load_from_array
from root_kinematics.domain import create_disk_domain
from root_kinematics.tracking import track_points
from root_kinematics.fitting import fit_logistic, eval_model, veloc_spec
from root_kinematics.kinematics import steady_state_analysis, compute_growth_zone_metrics
from root_kinematics.plotting import plot_steady_state_profile
from root_kinematics.pipeline import run_steady_state_kinematics, save_results

__all__ = [
    "load_image_stack",
    "load_image_folder",
    "load_from_array",
    "create_disk_domain",
    "track_points",
    "fit_logistic",
    "eval_model",
    "veloc_spec",
    "steady_state_analysis",
    "compute_growth_zone_metrics",
    "plot_steady_state_profile",
    "run_steady_state_kinematics",
    "save_results",
]
