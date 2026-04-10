"""
pipeline.py — Orchestrates DA3 annotation, Pi3X annotation, and scale fusion.

CLI usage
---------
# Minimal: provide the three required paths
python -m nav_annotate.pipeline \\
    --data_path  /data/run_001/frames \\
    --save_path  /data/run_001/annotated \\
    --imu_csv    /data/run_001/telemetry.csv

# Skip Pi3X (run DA3 + scale only)
python -m nav_annotate.pipeline \\
    --data_path  /data/run_001/frames \\
    --save_path  /data/run_001/annotated \\
    --imu_csv    /data/run_001/telemetry.csv \\
    --no_pi3x

# Use a config file
python -m nav_annotate.pipeline --config my_config.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from .config import (
    DataConfig, DA3Config, Pi3XConfig, ScaleFusionConfig, PipelineConfig,
)
from .dataset import NavigationDataset
from .annotators import DA3Annotator, Pi3XAnnotator
from .scale_fusion import ScaleFuser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
log = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Main pipeline function
# ---------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig, sequence_name: str = "sequence") -> dict:
    """
    Execute the full pipeline for a single sequence.

    Returns a summary dict with output paths and scale diagnostics.
    """
    t0 = time.time()
    summary = {}

    # ---- 1. Load dataset -------------------------------------------------
    log.info("Loading dataset from: %s", cfg.data.data_path)
    dataset = NavigationDataset(cfg.data)
    log.info("Dataset ready: %d frames", len(dataset))

    da3_data  = None
    pi3x_data = None

    # ---- 2. DA3 annotation -----------------------------------------------
    if cfg.run_da3:
        annotator = DA3Annotator(cfg.da3, cfg.data.save_path)
        da3_path  = annotator.run(dataset, sequence_name)
        da3_data  = DA3Annotator.load(str(da3_path))
        summary["da3_path"] = str(da3_path)
        log.info("DA3 done.  depth shape: %s", da3_data["depth"].shape)

    # ---- 3. Pi3X annotation ----------------------------------------------
    if cfg.run_pi3x:
        annotator  = Pi3XAnnotator(cfg.pi3x, cfg.data.save_path)
        pi3x_path  = annotator.run(dataset, sequence_name)
        pi3x_data  = Pi3XAnnotator.load(str(pi3x_path))
        summary["pi3x_path"] = str(pi3x_path)
        log.info("Pi3X done.  points shape: %s", pi3x_data["points"].shape)

    # ---- 4. Scale fusion -------------------------------------------------
    log.info("Running scale fusion…")
    fuser  = ScaleFuser(cfg.fusion, dataset)
    result = fuser.fuse(da3_data=da3_data, pi3x_data=pi3x_data)

    summary["s_depth"]    = result.s_depth
    summary["t_depth"]    = result.t_depth
    summary["s_pi3x"]     = result.s_pi3x
    summary["method"]     = result.method_used
    summary["n_anchors"]  = result.n_anchors
    summary["rmse_depth"] = result.rmse_depth
    summary["rmse_pi3x"]  = result.rmse_pi3x
    summary.update(result.meta)

    # ---- 5. Apply scale and re-save --------------------------------------
    if cfg.run_da3 and da3_data is not None:
        out = fuser.apply_scale(summary["da3_path"],  "da3",  result)
        summary["da3_metric_path"] = out

    if cfg.run_pi3x and pi3x_data is not None:
        out = fuser.apply_scale(summary["pi3x_path"], "pi3x", result)
        summary["pi3x_metric_path"] = out

    # ---- 6. Save summary -------------------------------------------------
    summary_path = Path(cfg.data.save_path) / f"{sequence_name}_summary.json"
    with open(summary_path, "w") as f:
        json.dump({k: (v if isinstance(v, (str, int, float, type(None)))
                       else float(v))
                   for k, v in summary.items()}, f, indent=2)

    summary["elapsed_s"] = round(time.time() - t0, 1)
    log.info("Pipeline complete in %.1f s", summary["elapsed_s"])
    log.info("Summary: s_depth=%.4f  t_depth=%.4f  RMSE=%.4f m  anchors=%d  method=%s",
             result.s_depth, result.t_depth, result.rmse_depth,
             result.n_anchors, result.method_used)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DA3 + Pi3X annotation pipeline with IMU/pose scale fusion",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Core paths
    p.add_argument("--data_path",    required=True,
                   help="Image directory or video file")
    p.add_argument("--save_path",    required=True,
                   help="Root output directory")
    p.add_argument("--imu_csv",      default=None,
                   help="CSV file with navigation telemetry")
    p.add_argument("--telemetry_dir", default=None,
                   help="Directory with per-frame .npy files (alternative to --imu_csv)")
    p.add_argument("--sequence",     default="sequence",
                   help="Name tag for output files")
    p.add_argument("--frame_interval", type=int, default=1,
                   help="Sample every N frames")

    # Model toggles
    p.add_argument("--no_da3",  action="store_true", help="Skip DA3")
    p.add_argument("--no_pi3x", action="store_true", help="Skip Pi3X")

    # DA3 options
    p.add_argument("--da3_model", default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    p.add_argument("--no_ray_pose", action="store_true",
                   help="Use cam head instead of ray head for DA3 poses")

    # Pi3X options
    p.add_argument("--pi3x_model", default="yyfz233/Pi3X")
    p.add_argument("--pi3x_chunk", type=int, default=16,
                   help="Frames per Pi3X forward pass")
    p.add_argument("--pi3x_dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])

    # Scale fusion options
    p.add_argument("--method", default="triangulation",
                   choices=["triangulation", "trajectory"],
                   help=(
                       "triangulation: feature tracking + triangulation + "
                       "affine IRLS (s+t); best for depth training data. "
                       "trajectory: WLS on camera baselines (s only); fast, "
                       "good for Pi3X / quick runs."
                   ))
    p.add_argument("--pose_source",  default="both",
                   choices=["da3", "pi3x", "both"])
    p.add_argument("--min_baseline", type=float, default=0.05,
                   help="Minimum GT displacement (m) to include a pair")
    p.add_argument("--no_speed",     action="store_true",
                   help="Do not use speed × dt as supplementary GT baseline")
    p.add_argument("--traj_smooth",  type=float, default=0.5,
                   help="Gaussian σ (frames) for trajectory smoothing; 0=off")

    # CSV column names (override defaults if your schema differs)
    p.add_argument("--col_time",  default="timestamp")
    p.add_argument("--col_px",    default="pos_x")
    p.add_argument("--col_py",    default="pos_y")
    p.add_argument("--col_pz",    default="pos_z")
    p.add_argument("--col_speed", default="speed")

    return p


def main():
    parser = _build_parser()
    args   = parser.parse_args()

    if args.imu_csv is None and args.telemetry_dir is None:
        parser.error("Either --imu_csv or --telemetry_dir must be provided.")

    data_cfg = DataConfig(
        data_path=args.data_path,
        save_path=args.save_path,
        imu_csv=args.imu_csv,
        telemetry_dir=args.telemetry_dir,
        frame_interval=args.frame_interval,
        col_time=args.col_time,
        col_px=args.col_px,
        col_py=args.col_py,
        col_pz=args.col_pz,
        col_speed=args.col_speed,
    )
    da3_cfg  = DA3Config(
        model_name=args.da3_model,
        use_ray_pose=not args.no_ray_pose,
    )
    pi3x_cfg = Pi3XConfig(
        model_name=args.pi3x_model,
        chunk_size=args.pi3x_chunk,
        dtype=args.pi3x_dtype,
    )
    fusion_cfg = ScaleFusionConfig(
        method=args.method,
        pose_source=args.pose_source,
        min_gt_baseline=args.min_baseline,
        use_speed_displacement=not args.no_speed,
        trajectory_smoothing_sigma=args.traj_smooth,
    )
    cfg = PipelineConfig(
        data=data_cfg,
        da3=da3_cfg,
        pi3x=pi3x_cfg,
        fusion=fusion_cfg,
        run_da3=not args.no_da3,
        run_pi3x=not args.no_pi3x,
    )

    summary = run_pipeline(cfg, sequence_name=args.sequence)

    print("\n--- Pipeline Summary ---")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
