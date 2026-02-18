"""
Tkinter GUI for Root Kinematics.

A modern-styled interface for loading image sequences, tracing root midlines,
and running the steady-state kinematics pipeline.

Convention:  The user draws the midline **from the root tip toward the base**.
The first drawn point is treated as the quiescent centre (QC) / root tip.
The root tip is the growing end.
"""

from __future__ import annotations

import threading
import traceback
from pathlib import Path
from tkinter import (
    Tk, Frame, Label, Canvas, StringVar, DoubleVar, IntVar,
    filedialog, messagebox,
    BOTH, LEFT, RIGHT, TOP, BOTTOM, X, Y, W, E, N, S,
    HORIZONTAL, DISABLED, NORMAL, END,
)
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

from root_kinematics.image_io import load_image_stack, load_image_folder, load_from_array
from root_kinematics.pipeline import run_steady_state_kinematics, save_results

# ── colour palette ───────────────────────────────────────────────────────────
_BG        = "#f5f6fa"
_SIDEBAR   = "#2c3e50"
_SIDEBAR_FG = "#ecf0f1"
_ACCENT    = "#27ae60"
_ACCENT_HV = "#2ecc71"
_DANGER    = "#e74c3c"
_CANVAS_BG = "#1a1a2e"
_SECTION   = "#34495e"


class RootKinematicsApp:
    """Main application window."""

    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("Root Kinematics")
        self.root.geometry("1200x750")
        self.root.minsize(960, 600)
        self.root.configure(bg=_BG)

        # Apply a ttk theme
        style = ttk.Style()
        style.theme_use("clam")
        self._configure_styles(style)

        # ── state ────────────────────────────────────────────────────────
        self._images: np.ndarray | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._drawn_points: list[tuple[float, float]] = []
        self._canvas_ids: list[int] = []
        self._mode: str = "idle"
        self._profile: dict | None = None
        self._zoom: float = 1.0

        # Tracking visualisation state
        self._point_list: np.ndarray | None = None   # (N, 2, T)
        self._current_frame: int = 0
        self._playing: bool = False
        self._play_after_id = None

        self._build_ui()

    # ── style configuration ──────────────────────────────────────────────

    @staticmethod
    def _configure_styles(s: ttk.Style) -> None:
        s.configure("Sidebar.TFrame", background=_SIDEBAR)
        s.configure("Sidebar.TLabel", background=_SIDEBAR, foreground=_SIDEBAR_FG,
                     font=("Segoe UI", 9))
        s.configure("SidebarTitle.TLabel", background=_SIDEBAR, foreground="#ffffff",
                     font=("Segoe UI", 11, "bold"))
        s.configure("SidebarSection.TLabel", background=_SECTION, foreground=_SIDEBAR_FG,
                     font=("Segoe UI", 9, "bold"), padding=(6, 3))
        s.configure("Accent.TButton", font=("Segoe UI", 9, "bold"))
        s.configure("Run.TButton", font=("Segoe UI", 10, "bold"))
        s.configure("Status.TLabel", background=_BG, font=("Segoe UI", 9))
        s.configure("Mode.TLabel", background=_BG, font=("Segoe UI", 9, "italic"),
                     foreground="#7f8c8d")
        s.configure("FrameCtrl.TFrame", background="#2c3e50")
        s.configure("FrameCtrl.TLabel", background="#2c3e50", foreground="#ecf0f1",
                     font=("Segoe UI", 9))
        s.configure("FrameCtrl.TButton", font=("Segoe UI", 9))

    # ── UI construction ──────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # ── sidebar (left) ───────────────────────────────────────────────
        sidebar = ttk.Frame(self.root, style="Sidebar.TFrame", width=240)
        sidebar.pack(side=LEFT, fill=Y)
        sidebar.pack_propagate(False)

        pad = {"padx": 10, "pady": 2}

        # Title
        ttk.Label(sidebar, text="Root Kinematics", style="SidebarTitle.TLabel").pack(
            anchor=W, padx=10, pady=(12, 8))

        # ── File section ─────────────────────────────────────────────────
        self._section_label(sidebar, "FILE")
        ttk.Button(sidebar, text="Load TIFF Folder", command=self._load_folder).pack(fill=X, **pad)
        ttk.Button(sidebar, text="Load Single TIFF", command=self._load_tiff).pack(fill=X, **pad)
        ttk.Button(sidebar, text="Load .npy File", command=self._load_npy).pack(fill=X, **pad)

        self._file_var = StringVar(value="No file loaded")
        ttk.Label(sidebar, textvariable=self._file_var, style="Sidebar.TLabel",
                  wraplength=210).pack(anchor=W, padx=10, pady=(0, 4))

        # ── Parameters section ───────────────────────────────────────────
        self._section_label(sidebar, "TRACKING")
        self._disk_radius = self._param_row(sidebar, "Disk Radius", 5, 100, 28)
        self._spacing     = self._param_row(sidebar, "Pixel Spacing", 1, 100, 4)
        self._threshold   = self._param_row(sidebar, "Edge Threshold", 0, 500, 10)

        # Spacing tooltip
        spacing_hint = ttk.Label(sidebar, text="  (px between tracked pts)",
                                 style="Sidebar.TLabel")
        spacing_hint.pack(anchor=W, padx=10, pady=(0, 2))

        # ── Imaging interval ─────────────────────────────────────────
        self._section_label(sidebar, "IMAGING INTERVAL")
        self._time_interval = self._param_row_float(
            sidebar, "Interval", 0.0001, 99999.0, 30.0, 1.0,
        )
        # Time-unit selector
        f_unit = Frame(sidebar, bg=_SIDEBAR)
        f_unit.pack(fill=X, padx=10, pady=1)
        ttk.Label(f_unit, text="Time Unit", style="Sidebar.TLabel",
                  width=14).pack(side=LEFT)
        self._time_unit = StringVar(value="sec")
        unit_cb = ttk.Combobox(
            f_unit, textvariable=self._time_unit, width=6,
            values=["sec", "min", "hr"], state="readonly",
        )
        unit_cb.pack(side=RIGHT)
        interval_hint = ttk.Label(
            sidebar,
            text="  (time between consecutive frames)",
            style="Sidebar.TLabel",
        )
        interval_hint.pack(anchor=W, padx=10, pady=(0, 2))

        self._section_label(sidebar, "ZONE CUTOFFS")
        self._rel_cutoff = self._param_row_float(sidebar, "REL Cutoff", 0.0, 1.0, 0.1, 0.01)
        self._per_cutoff = self._param_row_float(sidebar, "PER Cutoff", 0.0, 1.0, 0.5, 0.01)
        self._abs_cutoff = self._param_row_float(sidebar, "ABS Cutoff", 0.0, 0.1, 0.001, 0.0001)

        # ── Tools section ────────────────────────────────────────────────
        self._section_label(sidebar, "TOOLS")
        self._draw_btn = ttk.Button(sidebar, text="Draw Midline", command=self._start_draw)
        self._draw_btn.pack(fill=X, **pad)
        ttk.Button(sidebar, text="Clear All", command=self._clear_trace).pack(fill=X, **pad)

        # ── spacer ───────────────────────────────────────────────────────
        ttk.Frame(sidebar, style="Sidebar.TFrame").pack(fill=BOTH, expand=True)

        # ── Action buttons ───────────────────────────────────────────────
        self._run_btn = ttk.Button(sidebar, text="Run Analysis", style="Run.TButton",
                                   command=self._run_analysis)
        self._run_btn.pack(fill=X, padx=10, pady=(4, 2))
        self._save_btn = ttk.Button(sidebar, text="Save Results", command=self._save_results,
                                    state=DISABLED)
        self._save_btn.pack(fill=X, padx=10, pady=(2, 12))

        # ── main area (right) ────────────────────────────────────────────
        main = Frame(self.root, bg=_BG)
        main.pack(side=RIGHT, fill=BOTH, expand=True)

        # Canvas
        canvas_border = Frame(main, bg="#dfe6e9", padx=1, pady=1)
        canvas_border.pack(fill=BOTH, expand=True, padx=8, pady=(8, 0))

        self._canvas = Canvas(canvas_border, bg=_CANVAS_BG, highlightthickness=0,
                              cursor="crosshair")
        self._canvas.pack(fill=BOTH, expand=True)
        self._canvas.bind("<Button-1>", self._on_canvas_click)
        self._canvas.bind("<Button-3>", self._on_right_click)
        self._canvas.bind("<Configure>", self._on_canvas_resize)

        # ── Frame navigation controls ────────────────────────────────────
        self._frame_bar = Frame(main, bg="#2c3e50", height=40)
        self._frame_bar.pack(fill=X, padx=8, pady=(4, 0))
        self._frame_bar.pack_propagate(False)

        inner = Frame(self._frame_bar, bg="#2c3e50")
        inner.pack(expand=True)

        self._prev_btn = ttk.Button(inner, text="\u25c0 Prev", width=7,
                                    command=self._prev_frame, state=DISABLED)
        self._prev_btn.pack(side=LEFT, padx=(8, 4), pady=6)

        self._frame_slider = ttk.Scale(inner, from_=0, to=0, orient=HORIZONTAL,
                                       command=self._on_frame_slider, length=350)
        self._frame_slider.pack(side=LEFT, padx=4, pady=6)
        self._frame_slider.state(["disabled"])

        self._next_btn = ttk.Button(inner, text="Next \u25b6", width=7,
                                    command=self._next_frame, state=DISABLED)
        self._next_btn.pack(side=LEFT, padx=(4, 8), pady=6)

        self._play_btn = ttk.Button(inner, text="\u25b6 Play", width=8,
                                    command=self._toggle_play, state=DISABLED)
        self._play_btn.pack(side=LEFT, padx=(4, 8), pady=6)

        self._frame_label_var = StringVar(value="Frame - / -")
        ttk.Label(inner, textvariable=self._frame_label_var,
                  style="FrameCtrl.TLabel").pack(side=LEFT, padx=(8, 8))

        # Status bar
        status = Frame(main, bg=_BG, height=36)
        status.pack(fill=X, side=BOTTOM, padx=8, pady=(4, 8))

        self._mode_var = StringVar(value="")
        ttk.Label(status, textvariable=self._mode_var, style="Mode.TLabel").pack(side=LEFT)

        self._progress = ttk.Progressbar(status, length=200, mode="determinate")
        self._progress.pack(side=RIGHT, padx=(8, 0))

        self._status_var = StringVar(value="Load an image stack to begin.")
        ttk.Label(status, textvariable=self._status_var, style="Status.TLabel").pack(
            side=RIGHT, fill=X, expand=True)

    # ── sidebar widget helpers ───────────────────────────────────────────

    @staticmethod
    def _section_label(parent, text: str) -> None:
        ttk.Label(parent, text=f"  {text}", style="SidebarSection.TLabel").pack(
            fill=X, pady=(8, 2))

    @staticmethod
    def _param_row(parent, label: str, lo: int, hi: int, default: int) -> IntVar:
        f = Frame(parent, bg=_SIDEBAR)
        f.pack(fill=X, padx=10, pady=1)
        ttk.Label(f, text=label, style="Sidebar.TLabel", width=14).pack(side=LEFT)
        var = IntVar(value=default)
        sb = ttk.Spinbox(f, from_=lo, to=hi, textvariable=var, width=7)
        sb.pack(side=RIGHT)
        return var

    @staticmethod
    def _param_row_float(parent, label: str, lo: float, hi: float,
                         default: float, inc: float) -> DoubleVar:
        f = Frame(parent, bg=_SIDEBAR)
        f.pack(fill=X, padx=10, pady=1)
        ttk.Label(f, text=label, style="Sidebar.TLabel", width=14).pack(side=LEFT)
        var = DoubleVar(value=default)
        sb = ttk.Spinbox(f, from_=lo, to=hi, increment=inc, textvariable=var,
                         width=7, format="%.4f")
        sb.pack(side=RIGHT)
        return var

    # ── file loading ─────────────────────────────────────────────────────

    def _load_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select folder of TIFF images")
        if not folder:
            return
        try:
            self._images = load_image_folder(folder)
            name = Path(folder).name
            self._file_var.set(f"{name}/  ({self._images.shape[0]} frames)")
            self._after_load()
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))

    def _load_tiff(self) -> None:
        path = filedialog.askopenfilename(
            title="Select TIFF stack",
            filetypes=[("TIFF files", "*.tif *.tiff"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self._images = load_image_stack(path)
            self._file_var.set(f"{Path(path).name}  ({self._images.shape[0]} frames)")
            self._after_load()
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))

    def _load_npy(self) -> None:
        path = filedialog.askopenfilename(
            title="Select .npy file",
            filetypes=[("NumPy files", "*.npy"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self._images = load_from_array(path)
            self._file_var.set(f"{Path(path).name}  ({self._images.shape[0]} frames)")
            self._after_load()
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))

    def _after_load(self) -> None:
        T, H, W = self._images.shape
        self._status_var.set(f"Loaded {T} frames at {H}\u00d7{W} px")
        self._clear_trace()
        self._current_frame = 0
        self._display_frame(0)

    # ── canvas display ───────────────────────────────────────────────────

    def _display_frame(self, idx: int = 0) -> None:
        if self._images is None:
            return
        self._current_frame = idx
        frame = self._images[idx]
        img_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8, mode="L")

        cw = max(self._canvas.winfo_width(), 100)
        ch = max(self._canvas.winfo_height(), 100)
        self._zoom = min(cw / pil_img.width, ch / pil_img.height, 2.0)
        new_w = max(1, int(pil_img.width * self._zoom))
        new_h = max(1, int(pil_img.height * self._zoom))
        pil_img = pil_img.resize((new_w, new_h), Image.BILINEAR)

        self._photo = ImageTk.PhotoImage(pil_img)
        self._canvas.delete("all")
        # Centre the image on the canvas
        self._img_offset_x = (cw - new_w) // 2
        self._img_offset_y = (ch - new_h) // 2
        self._canvas.create_image(self._img_offset_x, self._img_offset_y,
                                  anchor="nw", image=self._photo)
        self._canvas_ids.clear()
        self._redraw_overlay()
        self._draw_tracking_disks(idx)

    def _on_canvas_resize(self, _event) -> None:
        if self._images is not None:
            self._display_frame(self._current_frame)

    # ── coordinate helpers ───────────────────────────────────────────────

    def _canvas_to_image(self, cx: int, cy: int) -> tuple[float, float]:
        """Convert canvas pixel to image (row, col)."""
        ox = getattr(self, "_img_offset_x", 0)
        oy = getattr(self, "_img_offset_y", 0)
        col = (cx - ox) / self._zoom
        row = (cy - oy) / self._zoom
        return row, col

    def _image_to_canvas(self, row: float, col: float) -> tuple[float, float]:
        """Convert image (row, col) to canvas pixel (x, y)."""
        ox = getattr(self, "_img_offset_x", 0)
        oy = getattr(self, "_img_offset_y", 0)
        return col * self._zoom + ox, row * self._zoom + oy

    # ── drawing interactions ─────────────────────────────────────────────

    def _start_draw(self) -> None:
        if self._images is None:
            messagebox.showinfo("Info", "Load an image first.")
            return
        self._mode = "draw"
        self._mode_var.set("MODE: Draw Midline")
        self._status_var.set(
            "Click from the ROOT TIP toward the BASE.  "
            "First click = root tip (QC).  Right-click to finish."
        )

    def _on_canvas_click(self, event) -> None:
        if self._images is None:
            return
        row, col = self._canvas_to_image(event.x, event.y)

        if self._mode == "draw":
            self._drawn_points.append((row, col))
            self._redraw_overlay()
            n = len(self._drawn_points)
            if n == 1:
                self._status_var.set(
                    "Root tip (QC) placed.  Continue clicking toward the base.  "
                    "Right-click to finish."
                )
            else:
                self._status_var.set(
                    f"{n} point(s).  Continue toward the base.  Right-click to finish."
                )

    def _on_right_click(self, _event) -> None:
        if self._mode == "draw" and len(self._drawn_points) >= 2:
            self._mode = "idle"
            self._mode_var.set("")
            spacing = self._spacing.get()
            pts = np.array(self._drawn_points)
            total_len = np.sum(np.sqrt(np.sum(np.diff(pts, axis=0) ** 2, axis=1)))
            n_pts = max(int(round(total_len / max(spacing, 1))), 2)
            self._status_var.set(
                f"Midline done ({len(self._drawn_points)} ctrl pts, "
                f"~{n_pts} tracked pts at {spacing} px spacing).  "
                "Click Run Analysis."
            )
            self._redraw_overlay()

    def _clear_trace(self) -> None:
        self._drawn_points.clear()
        self._point_list = None
        self._profile = None
        self._save_btn.config(state=DISABLED)
        self._mode = "idle"
        self._mode_var.set("")
        self._status_var.set("Trace cleared.")
        self._stop_playback()
        self._disable_frame_controls()
        self._redraw_overlay()

    # ── overlay rendering ────────────────────────────────────────────────

    def _redraw_overlay(self) -> None:
        for cid in self._canvas_ids:
            self._canvas.delete(cid)
        self._canvas_ids.clear()

        # Polyline
        if len(self._drawn_points) >= 2:
            coords = []
            for r, c in self._drawn_points:
                x, y = self._image_to_canvas(r, c)
                coords.extend([x, y])
            cid = self._canvas.create_line(*coords, fill="#3498db", width=2, smooth=True)
            self._canvas_ids.append(cid)

        # Control dots
        for idx, (r, c) in enumerate(self._drawn_points):
            x, y = self._image_to_canvas(r, c)
            if idx == 0:
                # First point = root tip (QC) — draw a green crosshair
                s = 7
                for item in [
                    self._canvas.create_oval(x - s, y - s, x + s, y + s,
                                             outline="#2ecc71", width=2),
                    self._canvas.create_line(x - s, y, x + s, y, fill="#2ecc71", width=2),
                    self._canvas.create_line(x, y - s, x, y + s, fill="#2ecc71", width=2),
                ]:
                    self._canvas_ids.append(item)
            else:
                rad = 3
                cid = self._canvas.create_oval(x - rad, y - rad, x + rad, y + rad,
                                               fill="#e74c3c", outline="#e74c3c")
                self._canvas_ids.append(cid)

    # ── tracking disk visualisation ──────────────────────────────────────

    def _draw_tracking_disks(self, frame_idx: int) -> None:
        """Draw disk outlines at tracked positions for the given frame."""
        if self._point_list is None:
            return

        disk_r = self._disk_radius.get()
        n_points = self._point_list.shape[0]
        r_canvas = disk_r * self._zoom

        # Gather centres for connecting line
        centres = []
        for pt in range(n_points):
            row = self._point_list[pt, 0, frame_idx]
            col = self._point_list[pt, 1, frame_idx]
            cx, cy = self._image_to_canvas(row, col)
            centres.append((cx, cy))

        # Draw connecting midline
        if len(centres) >= 2:
            flat = []
            for cx, cy in centres:
                flat.extend([cx, cy])
            cid = self._canvas.create_line(*flat, fill="#ffff00", width=1,
                                           smooth=True, dash=(4, 4))
            self._canvas_ids.append(cid)

        # Draw each disk
        for pt, (cx, cy) in enumerate(centres):
            # Disk outline
            cid = self._canvas.create_oval(
                cx - r_canvas, cy - r_canvas,
                cx + r_canvas, cy + r_canvas,
                outline="#00ffff", width=1,
            )
            self._canvas_ids.append(cid)

            # Centre dot (QC in green, rest in red)
            dot_r = 2
            colour = "#2ecc71" if pt == 0 else "#ff4444"
            cid = self._canvas.create_oval(
                cx - dot_r, cy - dot_r,
                cx + dot_r, cy + dot_r,
                fill=colour, outline=colour,
            )
            self._canvas_ids.append(cid)

    # ── frame navigation ─────────────────────────────────────────────────

    def _enable_frame_controls(self) -> None:
        n_frames = self._images.shape[0] if self._images is not None else 1
        self._frame_slider.config(to=n_frames - 1)
        self._frame_slider.set(0)
        self._frame_slider.state(["!disabled"])
        self._prev_btn.config(state=NORMAL)
        self._next_btn.config(state=NORMAL)
        self._play_btn.config(state=NORMAL)
        self._frame_label_var.set(f"Frame 1 / {n_frames}")

    def _disable_frame_controls(self) -> None:
        self._frame_slider.state(["disabled"])
        self._frame_slider.set(0)
        self._prev_btn.config(state=DISABLED)
        self._next_btn.config(state=DISABLED)
        self._play_btn.config(state=DISABLED)
        self._frame_label_var.set("Frame - / -")

    def _on_frame_slider(self, value) -> None:
        idx = int(float(value))
        if self._images is None or idx == self._current_frame:
            return
        self._display_frame(idx)
        n_frames = self._images.shape[0]
        self._frame_label_var.set(f"Frame {idx + 1} / {n_frames}")

    def _prev_frame(self) -> None:
        if self._images is None:
            return
        if self._current_frame > 0:
            new_idx = self._current_frame - 1
            self._frame_slider.set(new_idx)
            self._display_frame(new_idx)
            self._frame_label_var.set(
                f"Frame {new_idx + 1} / {self._images.shape[0]}")

    def _next_frame(self) -> None:
        if self._images is None:
            return
        if self._current_frame < self._images.shape[0] - 1:
            new_idx = self._current_frame + 1
            self._frame_slider.set(new_idx)
            self._display_frame(new_idx)
            self._frame_label_var.set(
                f"Frame {new_idx + 1} / {self._images.shape[0]}")

    def _toggle_play(self) -> None:
        if self._playing:
            self._stop_playback()
        else:
            self._playing = True
            self._play_btn.config(text="\u23f8 Pause")
            self._play_step()

    def _stop_playback(self) -> None:
        self._playing = False
        self._play_btn.config(text="\u25b6 Play")
        if self._play_after_id is not None:
            self.root.after_cancel(self._play_after_id)
            self._play_after_id = None

    def _play_step(self) -> None:
        if not self._playing or self._images is None:
            self._stop_playback()
            return
        if self._current_frame < self._images.shape[0] - 1:
            self._next_frame()
            self._play_after_id = self.root.after(200, self._play_step)
        else:
            self._stop_playback()

    # ── midline resampling ───────────────────────────────────────────────

    def _build_initial_points(self) -> np.ndarray:
        """Resample the user-drawn midline at the requested pixel spacing.

        The first drawn point is the root tip (QC).  Points are ordered
        tip → base.
        """
        pts = np.array(self._drawn_points)
        diffs = np.diff(pts, axis=0)
        seg_len = np.sqrt((diffs ** 2).sum(axis=1))
        cum_len = np.concatenate([[0], np.cumsum(seg_len)])
        total_len = cum_len[-1]

        spacing = max(self._spacing.get(), 1)
        n_points = max(int(round(total_len / spacing)), 2)
        sample_dists = np.linspace(0, total_len, n_points)

        resampled = np.column_stack([
            np.interp(sample_dists, cum_len, pts[:, 0]),
            np.interp(sample_dists, cum_len, pts[:, 1]),
        ])

        # First point is already the root tip / QC (user draws tip → base).
        return resampled

    # ── run pipeline ─────────────────────────────────────────────────────

    def _run_analysis(self) -> None:
        if self._images is None:
            messagebox.showwarning("No Data", "Load an image stack first.")
            return
        if len(self._drawn_points) < 2:
            messagebox.showwarning("No Midline",
                                   "Draw a midline (at least 2 points, tip → base).")
            return

        initial_points = self._build_initial_points()
        self._run_btn.config(state=DISABLED)
        self._save_btn.config(state=DISABLED)
        self._stop_playback()
        self._disable_frame_controls()
        self._progress["value"] = 0

        def _work():
            try:
                profile = run_steady_state_kinematics(
                    images=self._images,
                    initial_points=initial_points,
                    disk_radius=self._disk_radius.get(),
                    threshold=self._threshold.get(),
                    rel_cutoff=self._rel_cutoff.get(),
                    per_cutoff=self._per_cutoff.get(),
                    abs_cutoff=self._abs_cutoff.get(),
                    time_interval=self._time_interval.get(),
                    time_unit=self._time_unit.get(),
                    progress_callback=self._progress_cb,
                )
                self.root.after(0, self._on_done, profile)
            except Exception:
                tb = traceback.format_exc()
                self.root.after(0, self._on_error, tb)

        threading.Thread(target=_work, daemon=True).start()

    def _progress_cb(self, stage: str, current: int, total: int) -> None:
        def _u():
            if stage == "tracking":
                pct = (current / max(total, 1)) * 90
                self._progress["value"] = pct
                self._status_var.set(f"Tracking frame {current} / {total} ...")
            elif stage == "analysis":
                self._progress["value"] = 92
                self._status_var.set("Fitting velocity model ...")
            elif stage == "metrics":
                self._progress["value"] = 96
                self._status_var.set("Computing growth-zone metrics ...")
            elif stage == "done":
                self._progress["value"] = 100
        self.root.after(0, _u)

    def _on_done(self, profile: dict) -> None:
        self._profile = profile
        self._point_list = profile.get("point_list")
        self._run_btn.config(state=NORMAL)
        self._save_btn.config(state=NORMAL)
        self._status_var.set(
            "Analysis complete.  Use the frame controls to review tracking."
        )

        # Enable frame navigation and show first frame with disk overlay
        self._enable_frame_controls()
        self._current_frame = 0
        self._display_frame(0)

        import matplotlib.pyplot as plt
        from root_kinematics.plotting import plot_steady_state_profile
        fig = plot_steady_state_profile(profile)
        plt.show(block=False)

    def _on_error(self, tb_str: str) -> None:
        self._run_btn.config(state=NORMAL)
        self._status_var.set("Analysis failed.")
        messagebox.showerror("Error", tb_str)

    # ── save ─────────────────────────────────────────────────────────────

    def _save_results(self) -> None:
        if self._profile is None:
            return
        out_dir = filedialog.askdirectory(title="Select output folder")
        if not out_dir:
            return
        try:
            save_results(self._profile, out_dir)
            self._status_var.set(f"Saved to {out_dir}")
            messagebox.showinfo("Saved", f"Results saved to:\n{out_dir}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))


# ── entry point ──────────────────────────────────────────────────────────────

def launch() -> None:
    root = Tk()
    _app = RootKinematicsApp(root)
    root.mainloop()
