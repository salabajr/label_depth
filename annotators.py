"""
annotators.py — DA3 and Pi3X inference wrappers.

Each annotator accepts a NavigationDataset and writes per-sequence .npz
files into <save_path>/<model>/  with a standardised layout.

Saved keys (DA3):
    depth      : (N, H, W) float32   – metric depth in metres (DA3NESTED) or relative
    conf       : (N, H, W) float32   – per-pixel confidence [0, 1]
    extrinsics : (N, 3, 4) float32   – world-to-camera (OpenCV convention)
    intrinsics : (N, 3, 3) float32

Saved keys (Pi3X):
    points        : (N, H, W, 3) float32  – global point cloud
    local_points  : (N, H, W, 3) float32  – per-view local points
    conf          : (N, H, W) float32     – confidence (after sigmoid)
    camera_poses  : (N, 4, 4) float32     – camera-to-world (OpenCV)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
import torch

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dtype_from_str(s: str):
    return {"bfloat16": torch.bfloat16,
            "float16":  torch.float16,
            "float32":  torch.float32}[s]


def _npz_path(save_path: str, model_tag: str, stem: str) -> Path:
    out_dir = Path(save_path) / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{stem}.npz"


# ---------------------------------------------------------------------------
# DA3 annotator
# ---------------------------------------------------------------------------

class DA3Annotator:
    """
    Wraps DepthAnything3 for batch inference over a NavigationDataset.

    Parameters
    ----------
    cfg : DA3Config
    save_path : str
        Root output directory; writes to <save_path>/da3/<sequence>.npz
    """

    def __init__(self, cfg, save_path: str):
        self.cfg = cfg
        self.save_path = save_path
        self._model = None

    def _get_model(self):
        if self._model is None:
            from depth_anything_3.api import DepthAnything3
            log.info("Loading DA3 model: %s", self.cfg.model_name)
            self._model = (DepthAnything3
                           .from_pretrained(self.cfg.model_name)
                           .to(self.cfg.device)
                           .eval())
        return self._model

    def run(self, dataset, sequence_name: str = "sequence") -> Path:
        """
        Run DA3 over all frames in *dataset*.

        Returns
        -------
        Path to the saved .npz file.
        """
        out_path = _npz_path(self.save_path, "da3", sequence_name)
        if self.cfg.skip_existing and out_path.exists():
            log.info("DA3 output exists, skipping: %s", out_path)
            return out_path

        model = self._get_model()

        # Collect image paths (DA3 API accepts a list of path strings)
        imgs = [rec.image for rec in dataset]   # list of (H,W,3) uint8
        # Write to temp dir so DA3 can load them
        import tempfile, cv2
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, img in enumerate(imgs):
                p = Path(tmp) / f"{i:06d}.png"
                cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                paths.append(str(p))

            log.info("Running DA3 on %d frames…", len(paths))
            pred = model.inference(
                paths,
                use_ray_pose=self.cfg.use_ray_pose,
            )

        depth      = pred.depth.astype(np.float32)          # (N, H, W)
        conf       = pred.conf.astype(np.float32)           # (N, H, W)
        extrinsics = pred.extrinsics.astype(np.float32)     # (N, 3, 4)
        intrinsics = pred.intrinsics.astype(np.float32)     # (N, 3, 3)

        np.savez_compressed(
            str(out_path),
            depth=depth,
            conf=conf,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
        )
        log.info("DA3 saved → %s", out_path)
        return out_path

    @staticmethod
    def load(npz_path: str) -> dict:
        return dict(np.load(npz_path))


# ---------------------------------------------------------------------------
# Pi3X annotator
# ---------------------------------------------------------------------------

class Pi3XAnnotator:
    """
    Wraps Pi3X for chunked inference over a NavigationDataset.

    Large sequences are split into overlapping chunks of *chunk_size* frames;
    chunk outputs are concatenated (no stitching needed since Pi3X is
    permutation-equivariant and produces per-frame outputs).

    Parameters
    ----------
    cfg : Pi3XConfig
    save_path : str
        Root output directory; writes to <save_path>/pi3x/<sequence>.npz
    """

    def __init__(self, cfg, save_path: str):
        self.cfg = cfg
        self.save_path = save_path
        self._model = None

    def _get_model(self):
        if self._model is None:
            from pi3.models.pi3x import Pi3X
            log.info("Loading Pi3X model: %s", self.cfg.model_name)
            self._model = (Pi3X.from_pretrained(self.cfg.model_name)
                           .to(self.cfg.device)
                           .eval())
        return self._model

    @staticmethod
    def _pi3x_target_size(H: int, W: int, pixel_limit: int = 255_000):
        """Compute target (H, W) divisible by 14, respecting pixel budget."""
        import math
        scale = math.sqrt(pixel_limit / (W * H)) if W * H > 0 else 1
        k = round((W * scale) / 14)
        m = round((H * scale) / 14)
        while (k * 14) * (m * 14) > pixel_limit:
            if k / m > W / H:
                k -= 1
            else:
                m -= 1
        return max(1, m) * 14, max(1, k) * 14   # (H, W)

    def run(self, dataset, sequence_name: str = "sequence") -> Path:
        out_path = _npz_path(self.save_path, "pi3x", sequence_name)
        if self.cfg.skip_existing and out_path.exists():
            log.info("Pi3X output exists, skipping: %s", out_path)
            return out_path

        model  = self._get_model()
        device = self.cfg.device
        dtype  = _dtype_from_str(self.cfg.dtype)
        chunk  = self.cfg.chunk_size

        imgs = dataset.get_images_tensor()   # (N, 3, H, W) float32 [0,1]
        N, _, H_orig, W_orig = imgs.shape

        # Pi3X requires dimensions divisible by 14
        H_t, W_t = self._pi3x_target_size(H_orig, W_orig)
        if (H_t, W_t) != (H_orig, W_orig):
            log.info("Resizing for Pi3X: (%d, %d) → (%d, %d)", H_orig, W_orig, H_t, W_t)
            import torch.nn.functional as F
            imgs = F.interpolate(imgs, size=(H_t, W_t), mode="bilinear", align_corners=False)

        all_points       = []
        all_local_points = []
        all_conf         = []
        all_poses        = []

        for start in range(0, N, chunk):
            end  = min(start + chunk, N)
            batch = imgs[start:end].to(device)  # (n, 3, H, W)

            log.info("Pi3X chunk [%d:%d] / %d", start, end, N)
            with torch.no_grad():
                with torch.amp.autocast(device, dtype=dtype):
                    # Pi3X expects (B, N, 3, H, W)
                    out = model(batch[None])

            # out['points']       : (1, n, H, W, 3)
            # out['local_points'] : (1, n, H, W, 3)
            # out['conf']         : (1, n, H, W, 1)  – raw logits
            # out['camera_poses'] : (1, n, 4, 4)

            all_points.append(
                out["points"][0].float().cpu().numpy())          # (n,H,W,3)
            all_local_points.append(
                out["local_points"][0].float().cpu().numpy())
            conf_prob = torch.sigmoid(out["conf"][0, ..., 0])   # (n,H,W)
            all_conf.append(conf_prob.float().cpu().numpy())
            all_poses.append(
                out["camera_poses"][0].float().cpu().numpy())    # (n,4,4)

        points       = np.concatenate(all_points,       axis=0)  # (N,H,W,3)
        local_points = np.concatenate(all_local_points, axis=0)
        conf         = np.concatenate(all_conf,         axis=0)  # (N,H,W)
        camera_poses = np.concatenate(all_poses,        axis=0)  # (N,4,4)

        np.savez_compressed(
            str(out_path),
            points=points,
            local_points=local_points,
            conf=conf,
            camera_poses=camera_poses,
        )
        log.info("Pi3X saved → %s", out_path)
        return out_path

    @staticmethod
    def load(npz_path: str) -> dict:
        return dict(np.load(npz_path))
