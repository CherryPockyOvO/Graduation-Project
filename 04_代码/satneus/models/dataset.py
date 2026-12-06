"""Datasets.

OpticalDataset   : NeuS / IDR format  (image/*.png, mask/*.png, cameras_sphere.npz)
SPLDataset       : single-photon lidar histograms (spl/meta.json, spl/cameras_spl.npz, spl/hist_XXX.npz)
SPLPointDataset  : optional photon point cloud (spl/points.ply) for the 'points' supervision mode

Camera convention (both modalities): OpenCV pinhole, world_mat = K @ [R|t] (4x4, world->pixel),
scale_mat maps the normalised unit sphere to world (metric) coordinates:
        x_world = scale_mat @ x_norm      (scale_mat = [[s,0,0,cx],[0,s,0,cy],[0,0,s,cz],[0,0,0,1]])
The SAME scale_mat must be used for optical and SPL so that both live in one frame
(this is where the cross-modal registration enters).
"""
import glob
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def load_K_Rt_from_P(P):
    out = cv2.decomposeProjectionMatrix(P[:3, :4])
    K, R, t = out[0], out[1], out[2]
    K = K / K[2, 2]
    intrinsics = np.eye(4)
    intrinsics[:3, :3] = K
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.transpose()
    pose[:3, 3] = (t[:3] / t[3])[:, 0]
    return intrinsics.astype(np.float32), pose  # pose = cam-to-world


def _cams_from_npz(npz_path, n, prefix_world="world_mat_%d", prefix_scale="scale_mat_%d"):
    cams = np.load(npz_path)
    intr, poses, scale_mats = [], [], []
    for i in range(n):
        world_mat = cams[prefix_world % i].astype(np.float64)
        scale_mat = cams[prefix_scale % i].astype(np.float64)
        P = (world_mat @ scale_mat)[:3, :4]
        K, pose = load_K_Rt_from_P(P)
        intr.append(K)
        poses.append(pose)
        scale_mats.append(scale_mat)
    return np.stack(intr), np.stack(poses), scale_mats


def pixel_rays(intr, pose, xs, ys):
    """xs, ys: float pixel coordinates [M]. intr/pose: [M,4,4] or [4,4]. Returns normalised-frame rays."""
    p = torch.stack([xs, ys, torch.ones_like(xs)], -1)  # M,3
    if intr.dim() == 2:
        intr = intr[None].expand(len(xs), 4, 4)
        pose = pose[None].expand(len(xs), 4, 4)
    p = torch.matmul(torch.inverse(intr[:, :3, :3]), p[..., None])[..., 0]
    d = F.normalize(p, dim=-1)
    d = torch.matmul(pose[:, :3, :3], d[..., None])[..., 0]
    o = pose[:, :3, 3]
    return o, d


class OpticalDataset:
    def __init__(self, data_dir, device, image_dir="image", mask_dir="mask", camera_file="cameras_sphere.npz",
                 downscale=1, store_on_gpu=True):
        self.device = device
        img_paths = sorted(glob.glob(os.path.join(data_dir, image_dir, "*.png")) +
                           glob.glob(os.path.join(data_dir, image_dir, "*.jpg")))
        assert len(img_paths) > 0, f"no images in {os.path.join(data_dir, image_dir)}"
        self.n_images = len(img_paths)
        imgs, masks = [], []
        mask_paths = sorted(glob.glob(os.path.join(data_dir, mask_dir, "*.png")))
        self.has_mask = len(mask_paths) == self.n_images
        for i, p in enumerate(img_paths):
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if im.ndim == 2:
                im = np.repeat(im[..., None], 3, -1)
            alpha = None
            if im.shape[-1] == 4:
                alpha = im[..., 3]
                im = im[..., :3]
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
            if len(mask_paths) == self.n_images:
                m = cv2.imread(mask_paths[i], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            elif alpha is not None:
                m = alpha.astype(np.float32) / 255.0
                self.has_mask = True
            else:
                m = np.ones(im.shape[:2], np.float32)
            if downscale > 1:
                h, w = im.shape[:2]
                im = cv2.resize(im, (w // downscale, h // downscale), interpolation=cv2.INTER_AREA)
                m = cv2.resize(m, (w // downscale, h // downscale), interpolation=cv2.INTER_AREA)
            imgs.append(im)
            masks.append(m)
        tdev = device if store_on_gpu else "cpu"
        self.images = torch.from_numpy(np.stack(imgs)).to(tdev)       # [N,H,W,3]
        self.masks = torch.from_numpy(np.stack(masks))[..., None].to(tdev)  # [N,H,W,1]
        self.H, self.W = self.images.shape[1:3]

        intr, poses, scale_mats = _cams_from_npz(os.path.join(data_dir, camera_file), self.n_images)
        if downscale > 1:
            intr[:, :2, :3] /= downscale
        self.intrinsics = torch.from_numpy(intr).to(device)
        self.poses = torch.from_numpy(poses).to(device)
        self.scale_mat = scale_mats[0]
        print(f"[optical] {self.n_images} images {self.W}x{self.H}")

    def gen_random_rays(self, batch_size):
        """Random pixels across all images. Returns rays_o, rays_d, rgb, mask, img_idx."""
        idx = torch.randint(0, self.n_images, (batch_size,), device=self.images.device)
        px = torch.randint(0, self.W, (batch_size,), device=self.images.device)
        py = torch.randint(0, self.H, (batch_size,), device=self.images.device)
        rgb = self.images[idx, py, px].to(self.device)
        mask = self.masks[idx, py, px].to(self.device)
        idx, px, py = idx.to(self.device), px.to(self.device), py.to(self.device)
        o, d = pixel_rays(self.intrinsics[idx], self.poses[idx], px.float(), py.float())
        return o, d, rgb, mask, idx

    def gen_rays_at(self, img_idx, resolution_level=1):
        tx = torch.linspace(0, self.W - 1, self.W // resolution_level, device=self.device)
        ty = torch.linspace(0, self.H - 1, self.H // resolution_level, device=self.device)
        py, px = torch.meshgrid(ty, tx, indexing="ij")
        o, d = pixel_rays(self.intrinsics[img_idx], self.poses[img_idx], px.reshape(-1), py.reshape(-1))
        return o.reshape(*px.shape, 3), d.reshape(*px.shape, 3)

    def image_at(self, idx, resolution_level=1):
        img = (self.images[idx].cpu().numpy() * 255).astype(np.uint8)
        h, w = img.shape[:2]
        return cv2.resize(img, (w // resolution_level, h // resolution_level))


class SPLDataset:
    """Single-photon lidar histogram cube per view.

    spl/meta.json : {"bin_width": metres per bin (= c*dt/2), "irf_sigma": metres,
                     "n_views": V, ...}
    spl/cameras_spl.npz : world_mat_i, scale_mat_i (same convention as optical)
    spl/hist_XXX.npz : "hist" uint16/float [H,W,K]   photon counts per range bin
                       "t0"   float  range (metres) of the LEFT edge of bin 0
    """

    def __init__(self, data_dir, device, spl_dir="spl", signal_sample_ratio=0.5, window_margin=0.1,
                 store_on_gpu=False):
        self.device = device
        root = os.path.join(data_dir, spl_dir)
        with open(os.path.join(root, "meta.json")) as f:
            self.meta = json.load(f)
        hist_paths = sorted(glob.glob(os.path.join(root, "hist_*.npz")))
        self.n_views = len(hist_paths)
        assert self.n_views > 0, f"no hist_*.npz in {root}"
        intr, poses, scale_mats = _cams_from_npz(os.path.join(root, "cameras_spl.npz"), self.n_views)
        self.scale_mat = scale_mats[0]
        self.scale = float(self.scale_mat[0, 0])
        self.intrinsics = torch.from_numpy(intr).to(device)
        self.poses = torch.from_numpy(poses).to(device)

        bw = float(self.meta["bin_width"]) / self.scale            # normalised bin width
        self.bin_width_norm = bw
        self.sigma_irf_norm = float(self.meta["irf_sigma"]) / self.scale
        # Crop every view to a fixed window that covers the unit sphere seen from the sensor
        n_win = int(np.ceil((2.0 + 2 * window_margin) / bw))
        self.n_bins = n_win
        hists, starts, bgs = [], [], []
        for v, p in enumerate(hist_paths):
            dat = np.load(p)
            h = dat["hist"].astype(np.float32)
            t0 = float(dat["t0"]) / self.scale
            dist = float(torch.linalg.norm(self.poses[v, :3, 3]))      # sensor -> sphere centre (normalised)
            r_start = dist - 1.0 - window_margin
            k0 = int(np.floor((r_start - t0) / bw))
            H, W, K = h.shape
            out = np.zeros((H, W, n_win), np.float32)
            src0, src1 = max(k0, 0), min(k0 + n_win, K)
            if src1 > src0:
                out[..., src0 - k0:src1 - k0] = h[..., src0:src1]
            # bins outside the recorded gate are treated as missing -> mark with -1
            valid = np.zeros(n_win, bool)
            valid[max(0, -k0):max(0, min(n_win, K - k0))] = True
            out[..., ~valid] = -1.0
            hists.append(out)
            starts.append(t0 + k0 * bw)
            # background estimate per bin: the satellite covers only part of the frame, so the darker
            # half of the pixels is (mostly) pure background; average their counts per bin.
            vv = out[..., valid].reshape(H * W, -1)
            tot_px = vv.sum(-1)
            dark = vv[tot_px <= np.median(tot_px)]
            bgs.append(float(dark.mean()) + 1e-5)
        self.H, self.W = hists[0].shape[:2]
        tdev = device if store_on_gpu else "cpu"
        self.hist = torch.from_numpy(np.stack(hists)).to(tdev)            # [V,H,W,K]
        self.win_start = torch.tensor(starts, dtype=torch.float32, device=device)  # [V]
        self.bg_init = torch.tensor(bgs, dtype=torch.float32)
        valid = self.hist.clamp(min=0)
        tot = valid.sum(-1)                                               # [V,H,W]
        bg_tot = self.bg_init.to(tdev)[:, None, None] * self.n_bins
        # pixels with clearly more photons than background -> "signal pixels"
        self.signal_mask = (tot > bg_tot + 3.0 * torch.sqrt(bg_tot + 1.0) + 2.0)
        self.signal_idx = torch.nonzero(self.signal_mask.reshape(-1)).reshape(-1)
        self.signal_sample_ratio = signal_sample_ratio if len(self.signal_idx) > 0 else 0.0
        # refine the background with the non-signal pixels (still learnable during training)
        for v in range(self.n_views):
            hv = self.hist[v][~self.signal_mask[v].to(self.hist.device)]
            hv = hv[hv >= 0]
            if hv.numel() > 0:
                self.bg_init[v] = float(hv.float().mean()) + 1e-5
        bg_tot = self.bg_init.to(tdev)[:, None, None] * self.n_bins
        sig = (tot - bg_tot)[self.signal_mask]
        self.mean_signal_photons = float(sig.mean()) if sig.numel() > 0 else 1.0
        self.first_return = self._first_returns()  # [V*H*W] normalised range, nan = no detection
        n_det = int(torch.isfinite(self.first_return).sum())
        print(f"[spl] first-return detections: {n_det} px (used by the free-space loss)")
        print(f"[spl] {self.n_views} views {self.W}x{self.H}, window {self.n_bins} bins "
              f"(bin={self.meta['bin_width']} m, irf={self.meta['irf_sigma']} m), "
              f"signal px {len(self.signal_idx)}, mean signal photons/px {self.mean_signal_photons:.1f}, "
              f"bg/bin ~ {float(self.bg_init.mean()):.4f}")

    def _first_returns(self, k_sigma=4.0, min_photons=2.4, chunk=16384):
        """Range of the FIRST confident return per pixel (matched filter with the IRF + threshold).
        The first (not the strongest) peak is used so that a closer, weaker surface at an edge
        (e.g. a dark solar panel in front of the body) is never carved away."""
        bw, sig = self.bin_width_norm, self.sigma_irf_norm
        half = int(np.ceil(3 * sig / bw))
        ker = torch.exp(-0.5 * ((torch.arange(-half, half + 1) * bw) / sig) ** 2)
        HW = self.H * self.W
        h_all = self.hist.reshape(-1, self.n_bins)
        out = torch.full((h_all.shape[0],), float("nan"))
        for c0 in range(0, h_all.shape[0], chunk):
            h = h_all[c0:c0 + chunk].float().cpu().clamp(min=0)
            v = torch.arange(c0, c0 + len(h)) // HW
            bg = self.bg_init[v][:, None]
            filt = torch.nn.functional.conv1d((h - bg)[:, None], ker[None, None], padding=half)[:, 0]
            noise = torch.sqrt(bg[:, 0] * (ker ** 2).sum())
            thr = torch.clamp(k_sigma * noise, min=min_photons)
            has = (filt > thr[:, None]).any(1)                   # strict: is there a confident return?
            # lenient threshold for WHERE the first return starts: an early false crossing only makes the
            # carved segment shorter (safe); a missed weak front surface would carve it away (unsafe)
            thr_lo = torch.clamp(0.6 * k_sigma * noise, min=0.5 * min_photons)
            first = (filt > thr_lo[:, None]).float().argmax(1)
            # leading edge of the first return (no refinement towards the peak: a later peak could belong
            # to a farther surface behind a weak edge, which would make the carved segment unsafe)
            r = self.win_start.cpu()[v] + (first.float() + 0.5) * bw
            out[c0:c0 + chunk] = torch.where(has, r, torch.full_like(r, float("nan")))
        return out

    def _rays_from_flat(self, flat, jitter):
        HW = self.H * self.W
        v = flat // HW
        rem = flat % HW
        py, px = rem // self.W, rem % self.W
        xs, ys = px.float(), py.float()
        if jitter:  # stochastic beam footprint -> models mixed pixels at edges in expectation
            xs = xs + torch.rand_like(xs) - 0.5
            ys = ys + torch.rand_like(ys) - 0.5
        v_d, xs, ys = v.to(self.device), xs.to(self.device), ys.to(self.device)
        o, d = pixel_rays(self.intrinsics[v_d], self.poses[v_d], xs, ys)
        hist = self.hist.reshape(-1, self.n_bins)[flat.to(self.hist.device)].to(self.device)
        edges = self.win_start[v_d][:, None] + torch.arange(self.n_bins + 1, device=self.device)[None] * self.bin_width_norm
        r_first = self.first_return[flat.cpu()].to(self.device)
        return o, d, hist, edges, v_d, r_first

    def gen_random_rays(self, batch_size, jitter=True):
        n_sig = int(batch_size * self.signal_sample_ratio)
        n_uni = batch_size - n_sig
        total = self.n_views * self.H * self.W
        flat = [torch.randint(0, total, (n_uni,))]
        if n_sig > 0:
            sel = torch.randint(0, len(self.signal_idx), (n_sig,))
            flat.append(self.signal_idx.cpu()[sel])
        flat = torch.cat(flat)
        return self._rays_from_flat(flat, jitter)

    def rays_of_view(self, v):
        flat = torch.arange(self.H * self.W) + v * self.H * self.W
        return self._rays_from_flat(flat, jitter=False)


class SPLPointDataset:
    """Photon point cloud (e.g. after denoising / peak detection) in WORLD coordinates."""

    def __init__(self, ply_path, scale_mat, device):
        import trimesh
        pc = trimesh.load(ply_path)
        pts = np.asarray(pc.vertices, np.float64)
        inv = np.linalg.inv(scale_mat)
        pts = (inv[:3, :3] @ pts.T + inv[:3, 3:4]).T
        pts = pts[np.linalg.norm(pts, axis=1) < 1.0]
        self.points = torch.from_numpy(pts.astype(np.float32)).to(device)
        print(f"[spl-points] {len(self.points)} points")

    def sample(self, n):
        idx = torch.randint(0, len(self.points), (n,), device=self.points.device)
        return self.points[idx]
