"""Marching-cubes mesh extraction from the SDF network."""
import numpy as np
import torch
import trimesh
from skimage import measure


def extract_fields(bound_min, bound_max, resolution, query_func, device, block=64):
    X = torch.linspace(bound_min[0], bound_max[0], resolution).split(block)
    Y = torch.linspace(bound_min[1], bound_max[1], resolution).split(block)
    Z = torch.linspace(bound_min[2], bound_max[2], resolution).split(block)
    u = np.zeros([resolution, resolution, resolution], dtype=np.float32)
    with torch.no_grad():
        for xi, xs in enumerate(X):
            for yi, ys in enumerate(Y):
                for zi, zs in enumerate(Z):
                    xx, yy, zz = torch.meshgrid(xs, ys, zs, indexing="ij")
                    pts = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)], -1).to(device)
                    val = query_func(pts).reshape(len(xs), len(ys), len(zs)).cpu().numpy()
                    u[xi * block:xi * block + len(xs), yi * block:yi * block + len(ys), zi * block:zi * block + len(zs)] = val
    return u


def extract_mesh(sdf_func, bound_min, bound_max, resolution, threshold, device):
    u = extract_fields(bound_min, bound_max, resolution, sdf_func, device)
    if not (u.min() < threshold < u.max()):
        return None
    verts, faces, _, _ = measure.marching_cubes(u, level=threshold)
    b_min, b_max = np.asarray(bound_min), np.asarray(bound_max)
    verts = verts / (resolution - 1.0) * (b_max - b_min)[None] + b_min[None]
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=False)
    # make normals point outward (SDF > 0 outside)
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    # keep the largest components only (removes floaters)
    comps = mesh.split(only_watertight=False)
    if len(comps) > 1:
        areas = np.array([c.area for c in comps])
        keep = [c for c, a in zip(comps, areas) if a > 0.02 * areas.max()]
        mesh = trimesh.util.concatenate(keep)
    return mesh
