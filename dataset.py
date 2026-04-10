"""
NavigationDataset: loads video frames alongside interpolated IMU/pose telemetry.

Supports:
  - .mp4 / .mov / .avi video files  (via OpenCV)
  - directories of .jpg / .png images
  - CSV with positions, velocities, angular velocities, orientation, timestamps
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2


@dataclass
class FrameTelemetry:
    """All navigation data interpolated to a single frame timestamp."""
    timestamp: float          # seconds

    position: np.ndarray      # (3,) world-frame XYZ, metres
    velocity: np.ndarray      # (3,) linear velocity m/s
    angular_velocity: np.ndarray  # (3,) rad/s

    speed: float              # scalar m/s
    orientation: np.ndarray   # (4,) quaternion [w, x, y, z]

    # Derived (filled by dataset)
    dt: float = 0.0           # seconds since previous frame
    displacement_imu: float = 0.0   # |Δpos| from position field
    displacement_spd: float = 0.0   # speed × dt


@dataclass
class FrameRecord:
    index: int                # global frame index (after interval sampling)
    image: np.ndarray         # uint8 (H, W, 3) RGB
    telemetry: FrameTelemetry


def _load_telemetry_csv(path: str, cfg) -> dict:
    """
    Returns dict of column_name → np.ndarray, sorted by timestamp.
    cfg is a DataConfig; column names are read from it.
    """
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    def col(name):
        return np.array([float(r[name]) for r in rows])

    data = {
        "t":  col(cfg.col_time),
        "px": col(cfg.col_px), "py": col(cfg.col_py), "pz": col(cfg.col_pz),
        "vx": col(cfg.col_vx), "vy": col(cfg.col_vy), "vz": col(cfg.col_vz),
        "wx": col(cfg.col_wx), "wy": col(cfg.col_wy), "wz": col(cfg.col_wz),
        "speed": col(cfg.col_speed),
        "qw": col(cfg.col_qw), "qx": col(cfg.col_qx),
        "qy": col(cfg.col_qy), "qz": col(cfg.col_qz),
    }

    # Sort by time (telemetry might not be ordered)
    order = np.argsort(data["t"])
    return {k: v[order] for k, v in data.items()}


def _interp_at(t_query: np.ndarray, t_ref: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linear interpolation of 1-D or 2-D arrays along axis 0."""
    if values.ndim == 1:
        return np.interp(t_query, t_ref, values)
    return np.stack([np.interp(t_query, t_ref, values[:, c])
                     for c in range(values.shape[1])], axis=-1)


def _image_paths(directory: str) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(
        p for p in Path(directory).iterdir()
        if p.suffix.lower() in exts
    )
    return paths


class NavigationDataset:
    """
    Iterable dataset that yields FrameRecord objects.

    Usage
    -----
    ds = NavigationDataset(cfg.data)
    for rec in ds:
        # rec.image : uint8 RGB (H, W, 3)
        # rec.telemetry.position, .velocity, ...
    """

    def __init__(self, data_cfg):
        self.cfg = data_cfg
        self._frames: Optional[List[FrameRecord]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self._get_frames())

    def __getitem__(self, idx: int) -> FrameRecord:
        return self._get_frames()[idx]

    def __iter__(self):
        return iter(self._get_frames())

    def get_positions(self) -> np.ndarray:
        """Returns (N, 3) array of GT positions for all loaded frames."""
        return np.stack([r.telemetry.position for r in self._get_frames()])

    def get_timestamps(self) -> np.ndarray:
        return np.array([r.telemetry.timestamp for r in self._get_frames()])

    def get_images_tensor(self) -> "torch.Tensor":
        """Returns (N, 3, H, W) float32 [0, 1] tensor (lazy import torch)."""
        import torch
        imgs = np.stack([r.image for r in self._get_frames()])   # (N,H,W,3)
        return torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_frames(self) -> List[FrameRecord]:
        if self._frames is None:
            self._frames = self._load()
        return self._frames

    def _load(self) -> List[FrameRecord]:
        p = Path(self.cfg.data_path)
        if p.is_dir():
            frames = self._load_image_dir(p)
        else:
            frames = self._load_video(p)

        tele = self._load_and_interpolate(frames)

        records = []
        for i, (img, t) in enumerate(frames):
            te = tele[i]
            records.append(FrameRecord(index=i, image=img, telemetry=te))

        # Fill dt and displacement
        for i in range(1, len(records)):
            prev = records[i - 1].telemetry
            curr = records[i].telemetry
            curr.dt = curr.timestamp - prev.timestamp
            curr.displacement_imu = float(np.linalg.norm(curr.position - prev.position))
            curr.displacement_spd = curr.speed * curr.dt

        return records

    def _load_image_dir(self, path: Path):
        paths = _image_paths(str(path))
        step = self.cfg.frame_interval
        paths = paths[::step]
        result = []
        for p in paths:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            # Use filename-embedded timestamp if available, else index
            ts = self._ts_from_name(p.stem)
            result.append((img, ts))
        return result

    def _load_video(self, path: Path):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = self.cfg.frame_interval
        result, frame_idx = [], 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts = frame_idx / fps
                result.append((img, ts))
            frame_idx += 1
        cap.release()
        return result

    def _ts_from_name(self, stem: str) -> float:
        """Try to extract a unix/float timestamp from a filename, else return 0."""
        nums = re.findall(r"\d+(?:\.\d+)?", stem)
        if nums:
            return float(nums[-1])
        return 0.0

    def _load_and_interpolate(self, frames) -> List[FrameTelemetry]:
        if self.cfg.telemetry_dir is not None:
            return self._load_telemetry_npy(frames)

        t_frames = np.array([ts for _, ts in frames])
        tel = _load_telemetry_csv(self.cfg.imu_csv, self.cfg)
        t_ref = tel["t"]

        pos = _interp_at(t_frames, t_ref,
                         np.column_stack([tel["px"], tel["py"], tel["pz"]]))
        vel = _interp_at(t_frames, t_ref,
                         np.column_stack([tel["vx"], tel["vy"], tel["vz"]]))
        ang = _interp_at(t_frames, t_ref,
                         np.column_stack([tel["wx"], tel["wy"], tel["wz"]]))
        spd = _interp_at(t_frames, t_ref, tel["speed"])
        quat = _interp_at(t_frames, t_ref,
                          np.column_stack([tel["qw"], tel["qx"],
                                           tel["qy"], tel["qz"]]))

        result = []
        for i in range(len(frames)):
            result.append(FrameTelemetry(
                timestamp=float(t_frames[i]),
                position=pos[i],
                velocity=vel[i],
                angular_velocity=ang[i],
                speed=float(spd[i]),
                orientation=quat[i],
            ))
        return result

    def _load_telemetry_npy(self, frames) -> List[FrameTelemetry]:
        """Load per-frame .npy telemetry files (already aligned to video frames)."""
        d = Path(self.cfg.telemetry_dir)
        times = np.load(str(d / "frame_times.npy"))
        positions = np.load(str(d / "frame_positions.npy"))
        speeds = np.load(str(d / "frame_speeds.npy"))
        orientations = np.load(str(d / "frame_orientations.npy"))
        lin_vel = np.load(str(d / "frame_linear_velocities.npy"))
        ang_vel = np.load(str(d / "frame_angular_velocities.npy"))

        # Convert nanosecond int64 timestamps to float64 seconds
        if times.dtype in (np.int64, np.int32):
            times = times.astype(np.float64) / 1e9

        # Subsample by frame_interval to match video frame loading
        step = self.cfg.frame_interval
        indices = list(range(0, len(times), step))
        n_frames = len(frames)
        indices = indices[:n_frames]

        # Quaternion reorder if needed: ensure output is [w, x, y, z]
        if self.cfg.quat_convention == "xyzw":
            orientations = orientations[:, [3, 0, 1, 2]]

        result = []
        for i, idx in enumerate(indices):
            result.append(FrameTelemetry(
                timestamp=float(times[idx]),
                position=positions[idx].astype(np.float64),
                velocity=lin_vel[idx].astype(np.float64),
                angular_velocity=ang_vel[idx].astype(np.float64),
                speed=float(speeds[idx]),
                orientation=orientations[idx].astype(np.float64),
            ))
        return result
