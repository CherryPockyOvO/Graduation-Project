"""Mesh ray casting used by the data simulators.

Uses Embree (via trimesh + embreex) if installed — fast for large meshes.
Otherwise falls back to a chunked brute-force Moller–Trumbore in PyTorch (GPU if available),
which is fine for low/mid-poly meshes (<~50k faces).
"""
import numpy as np
import torch


def _cast_torch(V, F, origins, dirs, device, ray_chunk=4096, tri_chunk=65536):
    tri = torch.as_tensor(V[F], dtype=torch.float32, device=device)  # [T,3,3]
    v0 = tri[:, 0]
    e1 = tri[:, 1] - v0
    e2 = tri[:, 2] - v0
    O = torch.as_tensor(origins, dtype=torch.float32, device=device)
    D = torch.as_tensor(dirs, dtype=torch.float32, device=device)
    n = len(O)
    best_t = torch.full((n,), float("inf"), device=device)
    best_f = torch.full((n,), -1, dtype=torch.long, device=device)
    for r0 in range(0, n, ray_chunk):
        o = O[r0:r0 + ray_chunk, None]  # [R,1,3]
        d = D[r0:r0 + ray_chunk, None]
        bt = best_t[r0:r0 + ray_chunk]
        bf = best_f[r0:r0 + ray_chunk]
        for t0 in range(0, len(v0), tri_chunk):
            a, b, c = v0[None, t0:t0 + tri_chunk], e1[None, t0:t0 + tri_chunk], e2[None, t0:t0 + tri_chunk]
            pvec = torch.cross(d.expand(-1, a.shape[1], -1), c.expand(o.shape[0], -1, -1), dim=-1)
            det = (b * pvec).sum(-1)
            ok = det.abs() > 1e-12
            inv = 1.0 / torch.where(ok, det, torch.ones_like(det))
            tvec = o - a
            u = (tvec * pvec).sum(-1) * inv
            qvec = torch.cross(tvec, b.expand(o.shape[0], -1, -1), dim=-1)
            v = (d * qvec).sum(-1) * inv
            t = (c * qvec).sum(-1) * inv
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
            t = torch.where(hit, t, torch.full_like(t, float("inf")))
            tmin, imin = t.min(-1)
            better = tmin < bt
            bt[better] = tmin[better]
            bf[better] = imin[better] + t0
        best_t[r0:r0 + ray_chunk] = bt
        best_f[r0:r0 + ray_chunk] = bf
    t = best_t.cpu().numpy()
    f = best_f.cpu().numpy()
    t[f < 0] = np.inf
    return t, f


def cast_rays(mesh, origins, dirs, device=None):
    """Returns (t [N] distance along unit dirs, inf if miss;  face index [N], -1 if miss)."""
    origins = np.asarray(origins, np.float64)
    dirs = np.asarray(dirs, np.float64)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector  # needs `pip install embreex`
        inter = RayMeshIntersector(mesh)
        idx_tri, idx_ray, locs = inter.intersects_id(origins, dirs, multiple_hits=False, return_locations=True)
        t = np.full(len(origins), np.inf)
        f = np.full(len(origins), -1, np.int64)
        t[idx_ray] = np.linalg.norm(locs - origins[idx_ray], axis=-1)
        f[idx_ray] = idx_tri
        return t, f
    except Exception:
        pass
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return _cast_torch(np.asarray(mesh.vertices), np.asarray(mesh.faces), origins, dirs, device)


# ---------------------------------------------------------------------- camera helpers
def look_at(cam_pos, target=np.zeros(3), up=np.array([0.0, 0.0, 1.0])):
    """OpenCV-convention camera-to-world (x right, y down, z forward)."""
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    if abs(np.dot(z, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, cam_pos
    return c2w


def intrinsics(W, H, fov_deg):
    f = 0.5 * W / np.tan(0.5 * np.deg2rad(fov_deg))
    K = np.array([[f, 0, (W - 1) / 2.0], [0, f, (H - 1) / 2.0], [0, 0, 1.0]])
    return K


def world_mat(K, c2w):
    w2c = np.linalg.inv(c2w)
    P = np.eye(4)
    P[:3, :3] = K
    return P @ w2c


def pixel_rays_np(K, c2w, W, H, ss=1):
    """Rays for every pixel; ss>1 -> ss x ss sub-pixel rays per pixel (beam footprint).
    Returns origins [H,W,ss*ss,3], dirs [H,W,ss*ss,3]."""
    offs = (np.arange(ss) + 0.5) / ss - 0.5
    ox, oy = np.meshgrid(offs, offs)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    px = xs[..., None] + ox.reshape(-1)[None, None]
    py = ys[..., None] + oy.reshape(-1)[None, None]
    p = np.stack([px, py, np.ones_like(px)], -1)
    d = p @ np.linalg.inv(K).T
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    d = d @ c2w[:3, :3].T
    o = np.broadcast_to(c2w[:3, 3], d.shape).copy()
    return o, d


def orbit_positions(n, radius, elev_range=(-30, 60), seed=0, golden=True):
    """Camera centres around the origin (Fibonacci sphere restricted to an elevation band)."""
    rng = np.random.default_rng(seed)
    pts = []
    lo, hi = np.deg2rad(elev_range[0]), np.deg2rad(elev_range[1])
    for i in range(n):
        if golden:
            az = i * np.pi * (3 - np.sqrt(5))
            s = (i + 0.5) / n
            el = np.arcsin(np.sin(lo) + s * (np.sin(hi) - np.sin(lo)))
        else:
            az = rng.uniform(0, 2 * np.pi)
            el = np.arcsin(rng.uniform(np.sin(lo), np.sin(hi)))
        pts.append(radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
    return np.array(pts)
