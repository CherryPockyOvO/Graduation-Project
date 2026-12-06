"""Simulate single-photon lidar (SPAD array / Geiger-mode) histogram data from a 3D model.

Use this to turn ANY mesh of a satellite (CAD model, a mesh reconstructed from optical images
with VGGT/COLMAP, or a mesh built from real lidar points) into matched SPL data that lives in
the same normalised frame as your optical images.

Physical model per pixel (low-flux, no pile-up), integrated over an ss x ss beam footprint:
    lambda_k = N_sig * mean_sub[ rho * cos(theta) * IRF_k(r_sub) ]  +  b
    h_k ~ Poisson(lambda_k)
  N_sig : expected signal photons per pixel for rho=1, normal incidence, pixel fully covered
  b     : background (solar + dark counts) per bin
  IRF   : Gaussian, std irf_sigma (metres of range).  Range r = c*t/2, so
          bin_width = c*dt/2 (e.g. dt = 100 ps -> 1.5 cm)

Output folder (= <case>/spl):
    meta.json, cameras_spl.npz, hist_XXX.npz {hist [H,W,K] uint16, t0}, gt_depth_XXX.npy

Example:
    python tools/simulate_spl.py --mesh data/toy_sat/gt_mesh.ply --out data/toy_sat/spl \
        --scale_mat_from data/toy_sat/cameras_sphere.npz --n_views 16 --res 64 \
        --distance 40 --signal_photons 20 --bg_per_bin 0.01
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import trimesh
from scipy.special import erf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.raycast import (cast_rays, intrinsics, look_at, orbit_positions, pixel_rays_np,  # noqa: E402
                           world_mat)


def face_reflectivity_from_mesh(mesh, default=0.5):
    """Grey value of face/vertex colours if present, else constant."""
    try:
        vis = mesh.visual
        if hasattr(vis, "face_colors") and vis.kind in ("face", "vertex"):
            fc = np.asarray(vis.face_colors)[:, :3].astype(np.float64) / 255.0
            return 0.2 + 0.8 * fc.mean(-1)
    except Exception:
        pass
    return np.full(len(mesh.faces), default)


def simulate_view(mesh, face_rho, K, c2w, W, H, bin_width, irf_sigma, n_bins, t0, signal_photons,
                  bg_per_bin, ss=3, rng=None, device=None):
    rng = rng or np.random.default_rng()
    o, d = pixel_rays_np(K, c2w, W, H, ss)
    t, f = cast_rays(mesh, o.reshape(-1, 3), d.reshape(-1, 3), device=device)
    hit = np.isfinite(t)
    n_face = mesh.face_normals[np.clip(f, 0, None)]
    cos = np.abs((n_face * d.reshape(-1, 3)).sum(-1))  # two-sided surfaces (thin panels)
    amp = np.where(hit, face_rho[np.clip(f, 0, None)] * cos, 0.0) / (ss * ss)
    edges = t0 + np.arange(n_bins + 1) * bin_width
    lam = np.zeros((H * W, n_bins), np.float64)
    pix = np.repeat(np.arange(H * W), ss * ss)
    idx = np.nonzero(hit)[0]
    for s in range(0, len(idx), 20000):
        ii = idx[s:s + 20000]
        cdf = 0.5 * (1 + erf((edges[None, :] - t[ii, None]) / (irf_sigma * math.sqrt(2))))
        np.add.at(lam, pix[ii], amp[ii, None] * (cdf[:, 1:] - cdf[:, :-1]))
    lam = signal_photons * lam + bg_per_bin
    hist = rng.poisson(lam).astype(np.uint16).reshape(H, W, n_bins)
    # ground-truth depth: range of the centre sub-ray (inf on background)
    tc = t.reshape(H, W, ss * ss)[..., (ss * ss) // 2]
    return hist, tc.astype(np.float32)


def simulate_dataset(mesh, face_rho, out, scale_mat, c2ws=None, n_views=16, res=64, distance=40.0, fov=None,
                     elev=(-40, 60), bin_width=0.02, irf_sigma=0.03, gate=None, signal_photons=20.0,
                     bg_per_bin=0.01, ss=3, seed=1, device=None, verbose=True):
    center, radius = scale_mat[:3, 3], scale_mat[0, 0]
    if c2ws is None:
        c2ws = [look_at(center + p, center) for p in orbit_positions(n_views, distance, elev, seed=seed + 7, golden=False)]
    fov = fov or 2.2 * np.rad2deg(np.arcsin(min(radius / distance, 0.99)))
    W = H = res
    K = intrinsics(W, H, fov)
    gate = gate or 2.6 * radius
    n_bins = int(np.ceil(gate / bin_width))
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    cams = {}
    for v, c2w in enumerate(c2ws):
        dist = np.linalg.norm(c2w[:3, 3] - center)
        t0 = dist - gate / 2.0
        hist, depth = simulate_view(mesh, face_rho, K, c2w, W, H, bin_width, irf_sigma, n_bins, t0,
                                    signal_photons, bg_per_bin, ss, rng, device)
        np.savez_compressed(os.path.join(out, f"hist_{v:03d}.npz"), hist=hist, t0=np.float64(t0))
        np.save(os.path.join(out, f"gt_depth_{v:03d}.npy"), depth)
        cams[f"world_mat_{v}"] = world_mat(K, c2w)
        cams[f"scale_mat_{v}"] = scale_mat
        if verbose:
            print(f"[spl] view {v}: photons/px {hist.sum(-1).mean():.2f}, object px {np.isfinite(depth).sum()}")
    np.savez(os.path.join(out, "cameras_spl.npz"), **cams)
    meta = dict(bin_width=bin_width, irf_sigma=irf_sigma, n_bins=n_bins, n_views=len(c2ws),
                width=W, height=H, fov_deg=float(fov), distance=distance,
                signal_photons=signal_photons, bg_per_bin=bg_per_bin, simulated=True,
                note="ranges in metres; r = c*t/2; t0 = range of left edge of bin 0")
    with open(os.path.join(out, "meta.json"), "w") as fo:
        json.dump(meta, fo, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True, help="mesh in WORLD (metric) coordinates")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale_mat_from", default=None,
                    help="cameras_sphere.npz of the optical data -> reuse its scale_mat (shared frame)")
    ap.add_argument("--poses", default=None, help="optional npz with c2w [V,4,4] (OpenCV) to use instead of an orbit")
    ap.add_argument("--n_views", type=int, default=16)
    ap.add_argument("--res", type=int, default=64, help="SPAD array resolution (square)")
    ap.add_argument("--distance", type=float, default=40.0, help="sensor distance to object centre (m)")
    ap.add_argument("--fov", type=float, default=None, help="deg; default: fit the bounding sphere")
    ap.add_argument("--elev", type=float, nargs=2, default=[-40, 60])
    ap.add_argument("--bin_width", type=float, default=0.02, help="m (=c*dt/2)")
    ap.add_argument("--irf_sigma", type=float, default=0.03, help="m")
    ap.add_argument("--gate", type=float, default=None, help="gate length in m (default 2.6*radius)")
    ap.add_argument("--signal_photons", type=float, default=20.0)
    ap.add_argument("--bg_per_bin", type=float, default=0.01)
    ap.add_argument("--ss", type=int, default=3, help="sub-pixel rays per axis (beam footprint)")
    ap.add_argument("--rho", type=float, default=None, help="constant reflectivity (else from mesh colours)")
    ap.add_argument("--face_rho", default=None, help=".npy per-face reflectivity")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    if args.face_rho:
        face_rho = np.load(args.face_rho)
    elif args.rho is not None:
        face_rho = np.full(len(mesh.faces), args.rho)
    else:
        face_rho = face_reflectivity_from_mesh(mesh)

    if args.scale_mat_from:
        scale_mat = np.load(args.scale_mat_from)["scale_mat_0"]
    else:
        center = mesh.bounding_box.centroid
        radius = np.linalg.norm(mesh.vertices - center, axis=1).max() * 1.1
        scale_mat = np.diag([radius, radius, radius, 1.0])
        scale_mat[:3, 3] = center
    center, radius = scale_mat[:3, 3], scale_mat[0, 0]

    c2ws = np.load(args.poses)["c2w"] if args.poses else None
    simulate_dataset(mesh, face_rho, args.out, scale_mat, c2ws=c2ws, n_views=args.n_views, res=args.res,
                     distance=args.distance, fov=args.fov, elev=tuple(args.elev), bin_width=args.bin_width,
                     irf_sigma=args.irf_sigma, gate=args.gate, signal_photons=args.signal_photons,
                     bg_per_bin=args.bg_per_bin, ss=args.ss, seed=args.seed)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
