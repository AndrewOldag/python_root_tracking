"""
Image I/O — load TIFF stacks, TIFF folders, or numpy arrays as normalised
grayscale sequences.

Every loader returns a float64 array of shape (T, H, W) with values in [0, 1].
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

import numpy as np


# ── public loaders ───────────────────────────────────────────────────────────

def load_image_stack(path: str | Path) -> np.ndarray:
    """Load a single (possibly multi-frame) TIFF into (T, H, W) float64 [0, 1].

    Handles:
    * Grayscale single-frame  (H, W)                → (1, H, W)
    * RGB single-frame        (H, W, 3)             → (1, H, W)
    * Multi-frame grayscale   (T, H, W)             → (T, H, W)
    * Multi-frame RGB         (T, H, W, 3)          → (T, H, W)
    """
    import tifffile

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    raw = tifffile.imread(str(path))
    return _normalise_stack(raw)


def load_image_folder(folder: str | Path) -> np.ndarray:
    """Load every TIFF in *folder* as consecutive frames → (T, H, W) float64.

    Files are sorted in **natural** order (so ``img9.tif`` comes before
    ``img10.tif``).  Each file is expected to be a single-frame image.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    paths = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff")],
        key=lambda p: _natural_sort_key(p.name),
    )

    if not paths:
        raise FileNotFoundError(f"No .tif / .tiff files found in {folder}")

    import tifffile

    frames = []
    for p in paths:
        raw = tifffile.imread(str(p))
        gray = _to_gray_2d(raw)
        frames.append(gray)

    stack = np.stack(frames, axis=0).astype(np.float64)  # (T, H, W)
    if stack.max() > 1.0:
        stack = stack / _dtype_max_from_values(stack)

    return stack


def load_from_array(path_or_arr: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Accept a ``.npy`` path **or** a raw numpy array → (T, H, W) float64."""
    if isinstance(path_or_arr, (str, Path)):
        path_or_arr = Path(path_or_arr)
        if not path_or_arr.exists():
            raise FileNotFoundError(f"File not found: {path_or_arr}")
        arr = np.load(str(path_or_arr))
    else:
        arr = np.asarray(path_or_arr)

    return _normalise_stack(arr)


# ── internal helpers ─────────────────────────────────────────────────────────

def _normalise_stack(raw: np.ndarray) -> np.ndarray:
    """Take an arbitrarily-shaped image array and return (T, H, W) float64."""
    if raw.ndim == 2:
        # Grayscale single frame  (H, W)
        raw = raw[np.newaxis, ...]

    elif raw.ndim == 3:
        # Could be (T, H, W) grayscale  OR  (H, W, C) single RGB frame.
        # Heuristic: if last dim is 3 or 4 and the other two are much larger,
        # treat it as a single colour frame.
        if raw.shape[2] in (3, 4) and raw.shape[0] > 4 and raw.shape[1] > 4:
            raw = _to_gray_2d(raw)[np.newaxis, ...]

    elif raw.ndim == 4:
        # Multi-frame colour  (T, H, W, C) → convert each frame
        frames = [_to_gray_2d(raw[t]) for t in range(raw.shape[0])]
        raw = np.stack(frames, axis=0)

    if raw.ndim != 3:
        raise ValueError(f"Cannot interpret array of shape {raw.shape} as an image stack")

    raw = raw.astype(np.float64)
    if raw.max() > 1.0:
        raw = raw / _dtype_max_from_values(raw)

    return raw


def _to_gray_2d(frame: np.ndarray) -> np.ndarray:
    """Convert a single frame to 2-D grayscale (H, W).

    Accepts (H, W), (H, W, 3), or (H, W, 4).
    """
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] in (3, 4):
        # Weighted luminance (same as skimage.color.rgb2gray)
        r = frame[:, :, 0].astype(np.float64)
        g = frame[:, :, 1].astype(np.float64)
        b = frame[:, :, 2].astype(np.float64)
        return 0.2125 * r + 0.7154 * g + 0.0721 * b
    # Fall back: just take the first channel
    if frame.ndim == 3:
        return frame[:, :, 0].astype(np.float64)
    raise ValueError(f"Unexpected frame shape: {frame.shape}")


def _dtype_max_from_values(arr: np.ndarray) -> float:
    """Guess the normalisation divisor from array values / dtype."""
    if np.issubdtype(arr.dtype, np.integer):
        return float(np.iinfo(arr.dtype).max)
    mx = float(arr.max())
    if mx <= 1.0:
        return 1.0
    if mx <= 255.0:
        return 255.0
    if mx <= 65535.0:
        return 65535.0
    return mx


def _natural_sort_key(s: str):
    """Sort key that handles embedded numbers naturally.

    ``['f2', 'f10', 'f1']`` → ``['f1', 'f2', 'f10']``
    """
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", s)]
