"""Build a NeuS-style cameras_sphere.npz from known intrinsics/extrinsics (e.g. VGGT, COLMAP, simulator).

Input npz must contain
    intrinsic : [N,3,3]                     pinhole K (pixels)
    extrinsic : [N,3,4] or [N,4,4]          world-to-camera, OpenCV convention (VGGT output format)
and optionally
    points    : [M,3] world points (VGGT point map / sparse SfM points) to define the bounding sphere.

    python tools/cameras_from_extrinsics.py --cams my_vggt_cams.npz --out data/my_sat/cameras_sphere.npz
    # reuse the same scale_mat for the SPL cameras:
    python tools/cameras_from_extrinsics.py --cams spl_cams.npz --out data/my_sat/spl/cameras_spl.npz \
        --scale_mat_from data/my_sat/cameras_sphere.npz

If no points are given, the sphere is fitted to the region all cameras look at.
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale_mat_from", default=None)
    ap.add_argument("--radius_scale", type=float, default=1.1, help="margin of the bounding sphere")
    ap.add_argument("--percentile", type=float, default=99.0, help="robust radius from point distances")
    ap.add_argument("--image_scale", type=float, default=1.0,
                    help="if VGGT ran on resized images: original_size / vggt_size")
    args = ap.parse_args()
    d = np.load(args.cams)
    Ks = d["intrinsic"].astype(np.float64).copy()
    Ks[:, :2, :] *= args.image_scale
    E = d["extrinsic"].astype(np.float64)
    if E.shape[1] == 3:
        E = np.concatenate([E, np.tile([[[0, 0, 0, 1.0]]], (len(E), 1, 1))], 1)

    if args.scale_mat_from:
        scale_mat = np.load(args.scale_mat_from)["scale_mat_0"]
    else:
        if "points" in d:
            pts = d["points"].reshape(-1, 3)
            pts = pts[np.isfinite(pts).all(1)]
            center = np.median(pts, 0)
            radius = np.percentile(np.linalg.norm(pts - center, axis=1), args.percentile) * args.radius_scale
        else:
            # least-squares point closest to all optical axes
            A, b = np.zeros((3, 3)), np.zeros(3)
            for e in E:
                c2w = np.linalg.inv(e)
                o, z = c2w[:3, 3], c2w[:3, 2]
                P = np.eye(3) - np.outer(z, z)
                A += P
                b += P @ o
            center = np.linalg.solve(A, b)
            dists = [np.linalg.norm(np.linalg.inv(e)[:3, 3] - center) for e in E]
            radius = 0.3 * np.median(dists) * args.radius_scale
            print("WARNING: no points given; radius guessed from camera distance — check it!")
        scale_mat = np.diag([radius, radius, radius, 1.0])
        scale_mat[:3, 3] = center
    out = {}
    for i, (K, e) in enumerate(zip(Ks, E)):
        P = np.eye(4)
        P[:3, :3] = K
        out[f"world_mat_{i}"] = P @ e
        out[f"scale_mat_{i}"] = scale_mat
    np.savez(args.out, **out)
    print(f"saved {len(E)} cameras -> {args.out}\nscale_mat:\n{scale_mat}")


if __name__ == "__main__":
    main()
