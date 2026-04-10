"""
scale_fusion.py — Global metric scale recovery for DA3 and Pi3X outputs.

TWO METHODS  (select via ScaleFusionConfig.method)
═══════════════════════════════════════════════════

METHOD "triangulation"  (default — recommended for depth training data)
────────────────────────────────────────────────────────────────────────
Directly fits predicted depth pixel values against metric depth derived
from triangulation with GT IMU poses.

Pipeline per consecutive frame pair (i, i+1):
  1. LK optical flow: find M matching pixel pairs (p_i, p_j).
  2. Build projection matrices from GT IMU extrinsics + DA3 intrinsics.
  3. cv2.triangulatePoints → sparse metric 3D points X.
  4. Project X back to camera-i Z-axis → sparse metric depths D_metric.
  5. Sample DA3 depth map at tracked pixels → D_DA3[p_i].
  6. Accumulate (D_DA3, D_metric, conf) over all pairs.

Global solve (IRLS, Huber loss):
        D_metric  =  s* · D_DA3  +  t*

WHY affine (s + t)?
  DA3 is trained with an affine-invariant loss. Even the NESTED metric
  model produces depths that can carry a small global offset (t*) due
  to calibration drift, scene-level depth bias, or focal-length mismatch.
  For training a downstream depth model you want to remove this bias,
  not just the scale. Trajectory-only approaches cannot recover t*.

Best for: DA3 depth maps, especially when you want clean training labels.


METHOD "trajectory"  (fast — good for Pi3X, quick validation)
──────────────────────────────────────────────────────────────
Aligns the magnitude of predicted camera-centre displacements to GT IMU
displacements via closed-form weighted least squares:

        s* = Σ(w_i · t_gt_i · t_pred_i) / Σ(w_i · t_pred_i²)

This is valid because both DA3 and Pi3X output multi-view camera poses
whose translation scale is directly coupled to the depth scale inside a
consistent 3D representation.  No feature matching is needed.

Assumes no shift (t* = 0), which holds for:
  - Pi3X (scale-invariant multi-view geometry, zero-mean by construction)
  - DA3NESTED when the metric head is well-calibrated to the scene

May leave a residual depth offset for DA3 on scenes with strong depth bias.

Best for: Pi3X geometry, speed-critical pipelines, diagnostic validation.


COMBINED OUTPUT
───────────────
ScaleFusionResult contains:
  s_depth, t_depth   —  affine coeffs for DA3   (D_metric = s*D_da3 + t)
  s_pi3x             —  scale for Pi3X geometry  (pure multiplicative)
  method_used        —  which method produced s_depth / t_depth
  diagnostics        —  RMSE, anchor counts, per-method comparison
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ScaleFusionResult:
    # Primary outputs
    s_depth:   float         # affine scale for DA3 depth
    t_depth:   float         # affine shift for DA3 depth  (0 for trajectory method)
    s_pi3x:    Optional[float]  # scale for Pi3X geometry

    method_used: str         # "triangulation" | "trajectory"

    # Diagnostics
    n_anchors:    int        # triangulated depth points (0 for trajectory method)
    rmse_depth:   float      # metres, residual after applying (s, t) to DA3 depth
    rmse_pi3x:    float      # metres, trajectory residual for Pi3X

    # Cross-check: trajectory-based scale even when triangulation is primary
    s_trajectory: Optional[float]  # for comparison / sanity check

    meta: dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def _smooth1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    return (gaussian_filter1d(arr.astype(np.float64), sigma=sigma)
            .astype(np.float32)) if sigma > 0 else arr.astype(np.float32)


def _smooth_positions(pos: np.ndarray, sigma: float) -> np.ndarray:
    return np.stack([_smooth1d(pos[:, c], sigma) for c in range(3)], axis=1)


def _imu_to_extrinsics(positions: np.ndarray,
                        orientations: np.ndarray) -> np.ndarray:
    """
    (N,3) + (N,4)[w,x,y,z]  →  (N,3,4) world-to-camera extrinsics [R|t].
    R_wc = R_cw^T,  t_wc = -R_wc @ p_world
    """
    N = len(positions)
    ext = np.zeros((N, 3, 4), dtype=np.float32)
    for i in range(N):
        q = orientations[i]                         # [w,x,y,z]
        R_cw = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        R_wc = R_cw.T
        ext[i, :3, :3] = R_wc
        ext[i, :3,  3] = -R_wc @ positions[i]
    return ext


def _cam_centres_w2c(extrinsics: np.ndarray) -> np.ndarray:
    """(N,3,4) world-to-camera → (N,3) camera centres in world frame."""
    R, t = extrinsics[:, :3, :3], extrinsics[:, :3, 3]
    return -np.einsum("nij,nj->ni", R, t)


def _cam_centres_c2w(poses: np.ndarray) -> np.ndarray:
    """Pi3X camera_poses (N,4,4) cam-to-world → (N,3) centres."""
    return poses[:, :3, 3]


def _baselines(centres: np.ndarray) -> np.ndarray:
    """(N,3) → (N-1,) Euclidean displacements."""
    return np.linalg.norm(np.diff(centres, axis=0), axis=-1).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Feature tracking and triangulation  (Method A)
# ─────────────────────────────────────────────────────────────────────────────

def _lk_track(img1: np.ndarray, img2: np.ndarray,
               max_corners: int) -> Tuple[np.ndarray, np.ndarray]:
    """Lucas-Kanade sparse flow. Returns (pts1, pts2) (M,2) float32."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    pts = cv2.goodFeaturesToTrack(g1, maxCorners=max_corners,
                                   qualityLevel=0.01, minDistance=10)
    if pts is None or len(pts) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    pts2, status, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts, None)
    ok = status.ravel() == 1
    return pts.reshape(-1, 2)[ok], pts2.reshape(-1, 2)[ok]


def _triangulate_metric(pts1: np.ndarray, pts2: np.ndarray,
                          K1, K2, E1, E2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Triangulate matched points using metric extrinsics.
    Returns (pts3d (M,3), valid_mask (M,)).
    E1, E2: (3,4) world-to-camera.
    """
    P1 = (K1 @ E1).astype(np.float64)
    P2 = (K2 @ E2).astype(np.float64)
    Xh = cv2.triangulatePoints(P1, P2,
                                pts1.T.astype(np.float64),
                                pts2.T.astype(np.float64))
    Xh /= (Xh[3:4] + 1e-12)
    pts3d = Xh[:3].T.astype(np.float32)
    # Filter to points in front of camera 1 (positive Z depth)
    z1 = ((E1[:3, :3] @ pts3d.T).T + E1[:3, 3])[:, 2]
    return pts3d, z1 > 0.1


def _depth_from_3d(pts3d: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Project (M,3) world pts to Z depth in camera frame of E (3,4)."""
    Xc = (E[:3, :3] @ pts3d.T).T + E[:3, 3]
    return Xc[:, 2].astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Affine IRLS solver:  d_true = s * d_pred + t
# ─────────────────────────────────────────────────────────────────────────────

def _irls_affine(d_pred: np.ndarray, d_true: np.ndarray,
                  weights: np.ndarray,
                  n_iter: int = 6,
                  huber_delta: float = 0.5) -> Tuple[float, float]:
    """
    Iteratively Re-weighted Least Squares with Huber loss.
    Solves: d_true ≈ s * d_pred + t
    Returns (s, t) with s > 0 enforced.
    """
    w = weights.copy()
    s, t = 1.0, 0.0
    for _ in range(n_iter):
        A   = np.column_stack([d_pred, np.ones_like(d_pred)])
        AtW = A.T * w                                     # (2, M)
        try:
            params = np.linalg.solve(AtW @ A, AtW @ d_true)
        except np.linalg.LinAlgError:
            break
        s, t = float(params[0]), float(params[1])
        resid = np.abs(d_true - (s * d_pred + t))
        w = np.where(resid <= huber_delta,
                     weights,
                     weights * huber_delta / (resid + 1e-8))
    return max(s, 1e-4), t


# ─────────────────────────────────────────────────────────────────────────────
# Trajectory WLS solver  (Method B)
# ─────────────────────────────────────────────────────────────────────────────

def _wls_scale(t_pred: np.ndarray, t_gt: np.ndarray,
               w: np.ndarray) -> float:
    num = float(np.sum(w * t_gt * t_pred))
    den = float(np.sum(w * t_pred ** 2))
    return num / den if den > 1e-12 else 1.0


def _trajectory_weights(t_pred: np.ndarray, t_gt: np.ndarray,
                          conf: Optional[np.ndarray],
                          min_baseline: float,
                          outlier_pct: float) -> np.ndarray:
    w = np.ones(len(t_pred), dtype=np.float32)
    w[t_gt < min_baseline] = 0.0
    if conf is not None:
        w *= conf.clip(0, 1)
    active = (w > 0) & (t_pred > 1e-6)
    if active.sum() > 10:
        ps = np.where(t_pred > 1e-6, t_gt / t_pred, 0.0)
        w[ps > np.percentile(ps[active], outlier_pct)] = 0.0
    return w


# ─────────────────────────────────────────────────────────────────────────────
# Main fuser class
# ─────────────────────────────────────────────────────────────────────────────

class ScaleFuser:
    """
    Usage
    -----
    fuser  = ScaleFuser(cfg.fusion, dataset)
    result = fuser.fuse(da3_data=da3_dict, pi3x_data=pi3x_dict)
    fuser.apply_scale(da3_npz_path,  "da3",  result)
    fuser.apply_scale(pi3x_npz_path, "pi3x", result)
    """

    def __init__(self, cfg, dataset):
        self.cfg = cfg
        self.ds  = dataset

    # ── public ────────────────────────────────────────────────────────────

    def fuse(self,
             da3_data:  Optional[dict] = None,
             pi3x_data: Optional[dict] = None) -> ScaleFusionResult:

        positions    = self.ds.get_positions()
        orientations = np.stack([r.telemetry.orientation for r in self.ds])
        speed        = np.array([r.telemetry.speed for r in self.ds])
        dt           = np.array([r.telemetry.dt    for r in self.ds])

        gt_ext = _imu_to_extrinsics(positions, orientations)

        # ── DA3 depth scale ───────────────────────────────────────────
        s_depth, t_depth = 1.0, 0.0
        n_anchors, rmse_depth, s_traj = 0, float("nan"), None

        if da3_data is not None:
            if self.cfg.method == "triangulation":
                s_depth, t_depth, n_anchors, rmse_depth = \
                    self._triangulation_affine(da3_data, gt_ext)
                # Always compute trajectory scale as a cross-check
                s_traj = self._trajectory_scale_da3(da3_data, gt_ext,
                                                     positions, speed, dt)
            else:  # "trajectory"
                s_traj = self._trajectory_scale_da3(da3_data, gt_ext,
                                                     positions, speed, dt)
                s_depth = s_traj or 1.0
                t_depth = 0.0
                rmse_depth = self._eval_traj_rmse_da3(
                    da3_data, gt_ext, s_depth)

        # ── Pi3X geometry scale ───────────────────────────────────────
        s_pi3x, rmse_pi3x = None, float("nan")
        if pi3x_data is not None:
            s_pi3x, rmse_pi3x = self._pi3x_trajectory(
                pi3x_data, positions, speed, dt)

        log.info(
            "Scale fusion [%s] | DA3: s=%.4f t=%.4f anchors=%d RMSE=%.4fm "
            "| Pi3X: s=%.4f RMSE=%.4fm | traj_crosscheck: s=%.4f",
            self.cfg.method,
            s_depth, t_depth, n_anchors, rmse_depth or 0,
            s_pi3x or 0, rmse_pi3x or 0,
            s_traj or 0,
        )

        return ScaleFusionResult(
            s_depth=s_depth, t_depth=t_depth,
            s_pi3x=s_pi3x,
            method_used=self.cfg.method,
            n_anchors=n_anchors,
            rmse_depth=float(rmse_depth) if not np.isnan(rmse_depth) else 0.0,
            rmse_pi3x=float(rmse_pi3x)   if not np.isnan(rmse_pi3x)  else 0.0,
            s_trajectory=s_traj,
            meta=dict(N=len(positions),
                      shift_magnitude=abs(t_depth),
                      shift_fraction=abs(t_depth) / (s_depth + 1e-8)),
        )

    def apply_scale(self, npz_path: str, model: str,
                    result: ScaleFusionResult) -> str:
        """
        Load annotation .npz, write metric version alongside it.
        DA3: depth_metric = (s * depth + t).clip(0)
        Pi3X: points_metric = s * points;  camera_poses_metric (translation scaled)
        """
        data = dict(np.load(npz_path))
        out  = str(npz_path).replace(".npz", "_metric.npz")

        if model == "da3":
            raw = data["depth"].astype(np.float32)
            data["depth_metric"] = (result.s_depth * raw + result.t_depth).clip(0)
            data["scale_s"]      = np.float32(result.s_depth)
            data["scale_t"]      = np.float32(result.t_depth)
            data["n_anchors"]    = np.int32(result.n_anchors)
            data["method"]       = np.bytes_(result.method_used)

        elif model == "pi3x":
            s = result.s_pi3x if result.s_pi3x is not None else result.s_depth
            data["points_metric"]       = data["points"].astype(np.float32) * s
            data["local_points_metric"] = data["local_points"].astype(np.float32) * s
            poses_s = data["camera_poses"].copy().astype(np.float32)
            poses_s[:, :3, 3] *= s
            data["camera_poses_metric"] = poses_s
            data["scale_s"]  = np.float32(s)
            data["scale_t"]  = np.float32(0.0)
            data["method"]   = np.bytes_("trajectory")

        np.savez_compressed(out, **data)
        log.info("Metric annotation → %s", out)
        return out

    # ── private: Method A ────────────────────────────────────────────────

    def _triangulation_affine(self, da3_data: dict,
                               gt_ext: np.ndarray):
        """
        Returns (s, t, n_anchors, rmse)
        """
        cfg        = self.cfg
        intrinsics = da3_data["intrinsics"]    # (N,3,3)
        depth_maps = da3_data["depth"]         # (N,H,W)
        conf_maps  = da3_data["conf"]          # (N,H,W)
        frames     = list(self.ds)
        N          = len(frames)

        all_dp, all_dm, all_w = [], [], []
        stride = max(1, cfg.pair_stride)

        for i in range(0, N - stride, stride):
            j  = i + stride
            E1 = gt_ext[i].astype(np.float64)
            E2 = gt_ext[j].astype(np.float64)
            K1 = intrinsics[i].astype(np.float64)
            K2 = intrinsics[j].astype(np.float64)

            pts1, pts2 = _lk_track(frames[i].image, frames[j].image,
                                    cfg.max_track_features)
            if len(pts1) < 8:
                continue

            pts3d, valid = _triangulate_metric(pts1, pts2, K1, K2, E1, E2)
            if valid.sum() < 4:
                continue

            pts3d = pts3d[valid]
            pix1  = pts1[valid].astype(int)
            d_m   = _depth_from_3d(pts3d, gt_ext[i])
            ok    = (d_m > 0.05) & (d_m < 200.0)
            if ok.sum() < 4:
                continue

            H, W = depth_maps[i].shape
            px = pix1[ok, 0].clip(0, W - 1)
            py = pix1[ok, 1].clip(0, H - 1)
            d_p = depth_maps[i][py, px].astype(np.float32)
            c_p = conf_maps[i][py, px].astype(np.float32)
            d_m = d_m[ok]

            pos_ok = d_p > 0
            if pos_ok.sum() < 4:
                continue

            all_dp.append(d_p[pos_ok])
            all_dm.append(d_m[pos_ok])
            all_w.append(c_p[pos_ok])

        if not all_dp:
            log.warning("Triangulation: no depth anchors found. Falling back "
                        "to s=1, t=0. Check that GT poses and frame pairs "
                        "have sufficient baseline.")
            return 1.0, 0.0, 0, float("nan")

        d_pred  = np.concatenate(all_dp)
        d_true  = np.concatenate(all_dm)
        weights = np.concatenate(all_w)
        weights = weights / (weights.sum() + 1e-8)

        s, t = _irls_affine(d_pred, d_true, weights,
                            cfg.irls_iterations, cfg.irls_huber_delta)
        rmse = float(np.sqrt(np.mean((d_true - (s * d_pred + t)) ** 2)))

        log.info("Triangulation affine: s=%.4f t=%.4f anchors=%d RMSE=%.4fm",
                 s, t, len(d_pred), rmse)
        return s, t, len(d_pred), rmse

    # ── private: Method B ────────────────────────────────────────────────

    def _trajectory_scale_da3(self, da3_data: dict,
                                gt_ext: np.ndarray,
                                positions: np.ndarray,
                                speed: np.ndarray,
                                dt: np.ndarray) -> Optional[float]:
        if "extrinsics" not in da3_data:
            return None
        pred_c = _cam_centres_w2c(da3_data["extrinsics"])
        gt_c   = _cam_centres_w2c(gt_ext.astype(np.float32))
        t_pred = _baselines(pred_c)
        t_gt   = self._gt_baselines(positions, speed, dt)
        conf_m = da3_data["conf"].mean((-1, -2))
        mean_c = 0.5 * (conf_m[:-1] + conf_m[1:])
        w = _trajectory_weights(t_pred, t_gt, mean_c,
                                self.cfg.min_gt_baseline,
                                self.cfg.outlier_percentile)
        return _wls_scale(t_pred, t_gt, w)

    def _eval_traj_rmse_da3(self, da3_data: dict,
                              gt_ext: np.ndarray, s: float) -> float:
        if "extrinsics" not in da3_data:
            return float("nan")
        pred_c = _cam_centres_w2c(da3_data["extrinsics"])
        gt_c   = _cam_centres_w2c(gt_ext.astype(np.float32))
        t_pred = _baselines(pred_c)
        t_gt   = _baselines(gt_c)
        return float(np.sqrt(np.mean((s * t_pred - t_gt) ** 2)))

    def _pi3x_trajectory(self, pi3x_data: dict,
                          positions: np.ndarray,
                          speed: np.ndarray,
                          dt: np.ndarray) -> Tuple[float, float]:
        pred_c = _cam_centres_c2w(pi3x_data["camera_poses"])
        conf   = pi3x_data["conf"]
        t_pred = _baselines(pred_c)
        t_gt   = self._gt_baselines(positions, speed, dt)
        mean_c = 0.5 * (conf[:-1].mean((-1, -2)) + conf[1:].mean((-1, -2)))
        w = _trajectory_weights(t_pred, t_gt, mean_c,
                                self.cfg.min_gt_baseline,
                                self.cfg.outlier_percentile)
        s    = _wls_scale(t_pred, t_gt, w)
        rmse = float(np.sqrt(np.mean(
            (s * t_pred - t_gt)[w > 0] ** 2))) if (w > 0).any() else 0.0
        log.info("Pi3X trajectory: s=%.4f RMSE=%.4fm pairs=%d/%d",
                 s, rmse, int((w > 0).sum()), len(w))
        return s, rmse

    def _gt_baselines(self, positions, speed, dt) -> np.ndarray:
        cfg = self.cfg
        pos_s = _smooth_positions(positions, cfg.trajectory_smoothing_sigma)
        t_gt  = _baselines(pos_s)
        if cfg.use_speed_displacement:
            spd_mid  = 0.5 * (speed[:-1] + speed[1:])
            t_gt_spd = (spd_mid * dt[1:]).astype(np.float32)
            dubious  = t_gt < cfg.min_gt_baseline * 0.5
            t_gt[dubious] = t_gt_spd[dubious]
        return t_gt
