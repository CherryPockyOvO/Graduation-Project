"""Generate a toy satellite scene with paired optical images + single-photon lidar histograms.

It is a self-contained test case so the full pipeline can be run before real data exist,
and a template for how your own data must look (see data/README.md).

    python tools/make_synthetic_satellite.py --out data/toy_sat
    python tools/make_synthetic_satellite.py --out data/toy_sat_small --n_images 16 --res 96 --spl_views 8 --spl_res 32

Produces:
    data/<case>/image/*.png  mask/*.png  cameras_sphere.npz  gt_mesh.ply
    data/<case>/spl/  (see tools/simulate_spl.py)
"""
import argparse
import os
import sys

import cv2
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.raycast import cast_rays, intrinsics, look_at, orbit_positions, pixel_rays_np, world_mat  # noqa: E402
from tools.simulate_spl import simulate_dataset  # noqa: E402


def build_satellite(panel_thickness=0.06):
    parts = []  # (mesh, rgb albedo, laser reflectivity)
    body = trimesh.creation.box(extents=[1.2, 1.2, 1.6])
    parts.append((body, [0.85, 0.62, 0.22], 0.60))  # gold MLI foil
    for s in (-1, 1):
        panel = trimesh.creation.box(extents=[2.4, 1.0, panel_thickness])
        panel.apply_translation([s * (0.6 + 0.35 + 1.2), 0.0, 0.0])
        parts.append((panel, [0.08, 0.12, 0.38], 0.25))  # solar cells
        boom = trimesh.creation.cylinder(radius=0.05, height=0.45, sections=16)
        boom.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        boom.apply_translation([s * (0.6 + 0.2), 0.0, 0.0])
        parts.append((boom, [0.6, 0.6, 0.6], 0.5))
    dish = trimesh.creation.cone(radius=0.55, height=0.3, sections=32)
    dish.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    dish.apply_translation([0.0, 0.0, 0.8 + 0.3 + 0.12])
    parts.append((dish, [0.92, 0.92, 0.9], 0.85))
    mast = trimesh.creation.cylinder(radius=0.05, height=0.25, sections=16)
    mast.apply_translation([0.0, 0.0, 0.8 + 0.12])
    parts.append((mast, [0.6, 0.6, 0.6], 0.5))
    ant = trimesh.creation.cylinder(radius=0.035, height=0.7, sections=12)
    ant.apply_translation([0.3, 0.3, -0.8 - 0.35])
    parts.append((ant, [0.7, 0.7, 0.7], 0.5))

    meshes, albedo, rho = [], [], []
    for m, c, r in parts:
        meshes.append(m)
        albedo.append(np.tile(c, (len(m.faces), 1)))
        rho.append(np.full(len(m.faces), r))
    mesh = trimesh.util.concatenate(meshes)
    return mesh, np.concatenate(albedo), np.concatenate(rho)


def render_optical(mesh, face_albedo, K, c2w, W, H, sun_dir, ss=2, ambient=0.06):
    o, d = pixel_rays_np(K, c2w, W, H, ss)
    t, f = cast_rays(mesh, o.reshape(-1, 3), d.reshape(-1, 3))
    hit = np.isfinite(t)
    fi = np.clip(f, 0, None)
    n = mesh.face_normals[fi]
    dd = d.reshape(-1, 3)
    n = np.where(((n * dd).sum(-1) > 0)[:, None], -n, n)  # face the camera
    diff = np.clip((n * sun_dir[None]).sum(-1), 0, None)
    # small specular lobe (foil / glass are shiny)
    h = sun_dir[None] - dd
    h /= np.linalg.norm(h, axis=-1, keepdims=True)
    spec = 0.25 * np.clip((n * h).sum(-1), 0, None) ** 40
    col = face_albedo[fi] * (ambient + 0.95 * diff[:, None]) + spec[:, None]
    col = np.where(hit[:, None], col, 0.0)
    col = col.reshape(H, W, ss * ss, 3).mean(2)
    mask = hit.reshape(H, W, ss * ss).mean(2)
    return np.clip(col, 0, 1), mask


def backlit_sun(view_dir, offset_deg, rng):
    """Sun direction (object -> sun) roughly BEHIND the satellite as seen from the camera:
    the angle between the camera's line of sight and the sun is `offset_deg`."""
    los = -view_dir / np.linalg.norm(view_dir)          # camera -> object
    a = rng.normal(size=3)
    a -= a.dot(los) * los
    a /= np.linalg.norm(a)
    t = np.deg2rad(offset_deg)
    return np.cos(t) * los + np.sin(t) * a


def add_glare_and_noise(img, K, c2w, sun_dir, glare, noise, rng):
    """Veiling glare from a sun just outside the field of view + sensor noise + 8-bit quantisation."""
    H, W = img.shape[:2]
    s_cam = c2w[:3, :3].T @ sun_dir
    if s_cam[2] > 1e-3:
        uv = (K @ (s_cam / s_cam[2]))[:2]
    else:  # sun behind the camera plane: put the glare source far off-image in that direction
        uv = np.array([W / 2, H / 2]) + 4 * W * s_cam[:2] / (np.linalg.norm(s_cam[:2]) + 1e-9)
    ys, xs = np.mgrid[0:H, 0:W]
    r = np.sqrt((xs - uv[0]) ** 2 + (ys - uv[1]) ** 2)
    r0 = 0.35 * W
    g = glare * (r0 / (r + r0)) ** 2 / ((r0 / (max(np.min(r), 0) + r0)) ** 2)  # = glare at the brightest pixel
    tint = np.array([1.0, 0.95, 0.85])
    out = img + g[..., None] * tint[None, None]
    sigma = np.sqrt(noise ** 2 + 0.02 * np.clip(out, 0, None) * noise)  # read noise + shot noise
    out = out + rng.normal(size=out.shape) * sigma
    glare_lum = g * tint.mean()
    return np.clip(np.round(np.clip(out, 0, 1) * 255) / 255, 0, 1), glare_lum


def threshold_mask(img, glare_field, noise):
    """Best-case segmentation under backlight: the smooth glare field is assumed perfectly known and
    subtracted, then |residual| > 3 sigma. What is still missed are the parts of the satellite that are
    themselves too dark (in shadow) to stand out from the noise -- the physical limit of backlit imagery."""
    lum = img.mean(-1) - glare_field
    m = (np.abs(lum) > max(3 * noise, 0.015)).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy_sat")
    ap.add_argument("--n_images", type=int, default=48)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--cam_distance", type=float, default=14.0)
    ap.add_argument("--vary_sun", action="store_true", help="different sun direction per image")
    ap.add_argument("--lighting", choices=["front", "backlit"], default="front",
                    help="backlit: sun behind the satellite for every image (strong backlight), with glare + noise")
    ap.add_argument("--backlit_offset", type=float, nargs=2, default=[20.0, 35.0],
                    help="deg between line of sight and sun (>half FOV puts the sun just outside the frame)")
    ap.add_argument("--glare", type=float, default=0.5, help="peak veiling-glare level (0-1)")
    ap.add_argument("--noise", type=float, default=0.01, help="sensor read noise std (0-1 scale)")
    ap.add_argument("--ambient", type=float, default=None, help="earthshine level (default 0.06 front / 0.02 backlit)")
    ap.add_argument("--mask_mode", choices=["gt", "threshold"], default=None,
                    help="gt = perfect silhouettes; threshold = segmented from the image (default for backlit)")
    ap.add_argument("--spl_views", type=int, default=16)
    ap.add_argument("--spl_res", type=int, default=64)
    ap.add_argument("--spl_distance", type=float, default=60.0)
    ap.add_argument("--bin_width", type=float, default=0.02)
    ap.add_argument("--irf_sigma", type=float, default=0.03)
    ap.add_argument("--signal_photons", type=float, default=20.0)
    ap.add_argument("--bg_per_bin", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "image"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "mask"), exist_ok=True)
    mesh, albedo, rho = build_satellite()
    # put the satellite somewhere not at the origin with a random attitude, like real data
    rng = np.random.default_rng(args.seed)
    T = trimesh.transformations.random_rotation_matrix(rng.random(3))
    T[:3, 3] = [3.0, -2.0, 1.5]
    mesh.apply_transform(T)
    mesh.export(os.path.join(args.out, "gt_mesh.ply"))
    np.save(os.path.join(args.out, "gt_face_reflectivity.npy"), rho)

    center = mesh.bounding_box.centroid
    radius = float(np.linalg.norm(mesh.vertices - center, axis=1).max() * 1.1)
    scale_mat = np.diag([radius, radius, radius, 1.0])
    scale_mat[:3, 3] = center
    print(f"object centre {center}, bounding radius {radius:.3f} m")

    fov = 2.2 * np.rad2deg(np.arcsin(radius / args.cam_distance))
    K = intrinsics(args.res, args.res, fov)
    cams = {}
    sun = np.array([0.4, -0.5, 0.75])
    sun /= np.linalg.norm(sun)
    backlit = args.lighting == "backlit"
    mask_mode = args.mask_mode or ("threshold" if backlit else "gt")
    ambient = args.ambient if args.ambient is not None else (0.02 if backlit else 0.06)
    lrng = np.random.default_rng(args.seed + 100)  # separate stream: geometry / SPL stay identical
    mask_iou = []
    for i, p in enumerate(orbit_positions(args.n_images, args.cam_distance, (-60, 75), seed=args.seed)):
        c2w = look_at(center + p, center)
        s = sun
        if args.vary_sun:
            s = lrng.normal(size=3)
            s /= np.linalg.norm(s)
        if backlit:
            s = backlit_sun(p, lrng.uniform(*args.backlit_offset), lrng)
        img, m = render_optical(mesh, albedo, K, c2w, args.res, args.res, s, ambient=ambient)
        if backlit:
            img, glare_field = add_glare_and_noise(img, K, c2w, s, args.glare, args.noise, lrng)
        else:
            glare_field = np.zeros(img.shape[:2])
        if backlit:
            # keep the raw frame for figures; training uses the glare-subtracted frame (preprocessing step
            # assumed perfect) so that the black-background assumption of the renderer still holds
            os.makedirs(os.path.join(args.out, "image_raw"), exist_ok=True)
            cv2.imwrite(os.path.join(args.out, "image_raw", f"{i:03d}.png"),
                        cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        if mask_mode == "threshold":
            m_gt = m > 0.5
            m = threshold_mask(img, glare_field, args.noise)
            mask_iou.append((m_gt & (m > 0.5)).sum() / max((m_gt | (m > 0.5)).sum(), 1))
        if backlit:
            img = np.clip(img - glare_field[..., None] * np.array([1.0, 0.95, 0.85])[None, None] / 0.9333, 0, 1)
        cv2.imwrite(os.path.join(args.out, "image", f"{i:03d}.png"),
                    cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(args.out, "mask", f"{i:03d}.png"), (m * 255).astype(np.uint8))
        cams[f"world_mat_{i}"] = world_mat(K, c2w)
        cams[f"scale_mat_{i}"] = scale_mat
        print(f"[optical] {i + 1}/{args.n_images}", end="\r")
    print()
    if mask_iou:
        print(f"[optical] segmented-mask IoU vs true silhouette: mean {np.mean(mask_iou):.3f}, min {np.min(mask_iou):.3f}")
    np.savez(os.path.join(args.out, "cameras_sphere.npz"), **cams)

    simulate_dataset(mesh, rho, os.path.join(args.out, "spl"), scale_mat, n_views=args.spl_views,
                     res=args.spl_res, distance=args.spl_distance, bin_width=args.bin_width,
                     irf_sigma=args.irf_sigma, signal_photons=args.signal_photons,
                     bg_per_bin=args.bg_per_bin, seed=args.seed + 1)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
