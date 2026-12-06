"""Classical single-photon processing baseline: histograms -> 3D photon point cloud.

Per pixel: subtract background, matched-filter with the Gaussian IRF, keep the strongest
peak if it passes a likelihood-ratio-like threshold, and back-project to 3D (world coords).
The result (spl/points.ply) is
  * a traditional baseline to compare against in the thesis, and
  * the input of the `spl_mode: points` ablation (SDF zero-set prior).

    python tools/hist_to_points.py --data data/toy_sat
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import trimesh
from scipy.ndimage import convolve1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.dataset import load_K_Rt_from_P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--spl_dir", default="spl")
    ap.add_argument("--k_sigma", type=float, default=4.0, help="detection threshold in Poisson std of background")
    ap.add_argument("--min_photons", type=float, default=3.0)
    args = ap.parse_args()
    root = os.path.join(args.data, args.spl_dir)
    meta = json.load(open(os.path.join(root, "meta.json")))
    bw, sig = meta["bin_width"], meta["irf_sigma"]
    cams = np.load(os.path.join(root, "cameras_spl.npz"))
    pts_all, val_all = [], []
    half = int(np.ceil(3 * sig / bw))
    ker = np.exp(-0.5 * ((np.arange(-half, half + 1) * bw) / sig) ** 2)
    for v, p in enumerate(sorted(glob.glob(os.path.join(root, "hist_*.npz")))):
        dat = np.load(p)
        h = dat["hist"].astype(np.float32)
        t0 = float(dat["t0"])
        H, W, K = h.shape
        bg = np.median(h)  # per-bin background estimate
        filt = convolve1d(h - bg, ker, axis=-1, mode="constant")
        k = filt.argmax(-1)
        peak = np.take_along_axis(filt, k[..., None], -1)[..., 0]
        noise = np.sqrt(max(bg, 1e-3) * (ker ** 2).sum())
        ok = (peak > args.k_sigma * noise) & (peak > args.min_photons * 0.8)
        # sub-bin refinement (parabolic)
        km = np.clip(k, 1, K - 2)
        y0 = np.take_along_axis(filt, (km - 1)[..., None], -1)[..., 0]
        y1 = np.take_along_axis(filt, km[..., None], -1)[..., 0]
        y2 = np.take_along_axis(filt, (km + 1)[..., None], -1)[..., 0]
        den = y0 - 2 * y1 + y2
        with np.errstate(divide="ignore", invalid="ignore"):
            off = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / den, 0.0)
        off = np.nan_to_num(off).clip(-0.5, 0.5)
        r = t0 + (km + 0.5 + off) * bw
        Kmat, pose = load_K_Rt_from_P(cams[f"world_mat_{v}"][:3, :4].astype(np.float64))
        ys, xs = np.nonzero(ok)
        pix = np.stack([xs, ys, np.ones_like(xs)], -1).astype(np.float64)
        d = pix @ np.linalg.inv(Kmat[:3, :3]).T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        d = d @ pose[:3, :3].T
        pts = pose[:3, 3][None] + d * r[ys, xs][:, None]
        pts_all.append(pts)
        val_all.append(peak[ys, xs])
        print(f"view {v}: {len(pts)} points")
    pts = np.concatenate(pts_all)
    out = os.path.join(root, "points.ply")
    trimesh.PointCloud(pts).export(out)
    print(f"saved {len(pts)} points -> {out}")


if __name__ == "__main__":
    main()
