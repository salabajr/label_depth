"""
Configuration dataclasses for the DA3 + Pi3X annotation pipeline.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional


@dataclass
class DataConfig:
    """Paths and frame-sampling settings for a navigation video dataset."""
    data_path: str                          # video file or image directory
    save_path: str                          # root output directory
    imu_csv: Optional[str] = None           # CSV with navigation telemetry
    telemetry_dir: Optional[str] = None     # directory with per-frame .npy files
    frame_interval: int = 1                 # sample every N frames

    # Quaternion convention for .npy telemetry: "wxyz" or "xyzw"
    quat_convention: Literal["wxyz", "xyzw"] = "wxyz"

    # CSV column names (only used when imu_csv is set)
    col_time:     str = "timestamp"
    col_px:       str = "pos_x"
    col_py:       str = "pos_y"
    col_pz:       str = "pos_z"
    col_vx:       str = "vel_x"
    col_vy:       str = "vel_y"
    col_vz:       str = "vel_z"
    col_wx:       str = "ang_vel_x"
    col_wy:       str = "ang_vel_y"
    col_wz:       str = "ang_vel_z"
    col_speed:    str = "speed"
    col_qw:       str = "quat_w"
    col_qx:       str = "quat_x"
    col_qy:       str = "quat_y"
    col_qz:       str = "quat_z"


@dataclass
class DA3Config:
    """Depth Anything 3 inference settings."""
    model_name: str = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
    device: str = "cuda"
    use_ray_pose: bool = True               # more accurate pose from ray head
    batch_size: int = 8                     # frames per forward pass
    # if True, skip inference when output already exists
    skip_existing: bool = True


@dataclass
class Pi3XConfig:
    """Pi3X inference settings."""
    model_name: str = "yyfz233/Pi3X"
    device: str = "cuda"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    # frames per chunk sent to Pi3X (memory-limited)
    chunk_size: int = 16
    skip_existing: bool = True


@dataclass
class ScaleFusionConfig:
    """IMU / pose fusion settings for global optimal scale recovery."""
    # Which scale-recovery method to use for DA3 depth:
    #   "triangulation" — feature tracking + cv2.triangulatePoints + affine IRLS
    #                     recovers both scale AND shift; best for depth training labels
    #   "trajectory"    — WLS on predicted vs GT camera-centre displacements
    #                     scale only (t=0); fast, good for Pi3X and quick validation
    method: Literal["triangulation", "trajectory"] = "triangulation"

    # ── Method A (DA3 depth affine fit via triangulation) ──
    # How many frames to skip between paired frames for triangulation
    pair_stride: int = 5
    # Max LK features to track per pair
    max_track_features: int = 500
    # IRLS iterations for affine fit
    irls_iterations: int = 5
    # Huber delta (metres) for IRLS robustness
    irls_huber_delta: float = 0.5

    # ── Method B (Pi3X trajectory WLS) ──
    pose_source: Literal["da3", "pi3x", "both"] = "both"
    min_gt_baseline: float = 0.05
    trajectory_smoothing_sigma: float = 0.5
    use_conf_weights: bool = True
    use_speed_displacement: bool = True
    outlier_percentile: float = 95.0


@dataclass
class PipelineConfig:
    data:   DataConfig
    da3:    DA3Config    = field(default_factory=DA3Config)
    pi3x:   Pi3XConfig   = field(default_factory=Pi3XConfig)
    fusion: ScaleFusionConfig = field(default_factory=ScaleFusionConfig)
    run_da3:  bool = True
    run_pi3x: bool = True
