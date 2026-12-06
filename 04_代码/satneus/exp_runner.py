"""SatNeuS: cross-modal (optical + single-photon lidar) neural surface reconstruction of satellites.

Usage (from the project root):
    python exp_runner.py --conf confs/sat_fusion.yaml --case toy_sat --mode train
    python exp_runner.py --conf confs/sat_fusion.yaml --case toy_sat --mode validate_mesh --is_continue
    python exp_runner.py --conf confs/sat_fusion.yaml --case toy_sat --mode render --is_continue
Extra config overrides:  --set train.end_iter=20000 model.sdf_network.d_hidden=128
"""
import argparse
import copy
import json
import logging
import os
import shutil
import time
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import yaml
from tqdm import tqdm

from models.dataset import OpticalDataset, SPLDataset, SPLPointDataset
from models.fields import (ReflectivityNetwork, RenderingNetwork, SDFNetwork, SingleVarianceNetwork,
                           SPLSensorParams)
from models.renderer import NeuSRenderer, near_far_from_sphere
from models.transient import poisson_deviance, render_transient
from models.mesh import extract_mesh

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard optional
    SummaryWriter = None


def load_conf(path, case, overrides):
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("CASE_NAME", case)
    conf = yaml.safe_load(text)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = conf
        keys = key.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = yaml.safe_load(val)
    return conf


class Runner:
    def __init__(self, conf, mode="train", is_continue=False, device="cuda"):
        self.conf = conf
        self.device = torch.device(device)
        g = conf["general"]
        self.base_exp_dir = g["base_exp_dir"]
        os.makedirs(self.base_exp_dir, exist_ok=True)
        tc = conf["train"]
        self.end_iter = tc["end_iter"]
        self.save_freq = tc["save_freq"]
        self.report_freq = tc["report_freq"]
        self.val_freq = tc["val_freq"]
        self.val_mesh_freq = tc["val_mesh_freq"]
        self.val_mesh_res = tc.get("val_mesh_resolution", 512)
        self.learning_rate = tc["learning_rate"]
        self.learning_rate_alpha = tc["learning_rate_alpha"]
        self.warm_up_end = tc.get("warm_up_end", 0)
        self.anneal_end = tc.get("anneal_end", 0)
        self.batch_size = tc["batch_size"]
        self.spl_batch_size = tc.get("spl_batch_size", self.batch_size)
        self.validate_resolution_level = tc.get("validate_resolution_level", 4)
        self.use_optical = tc.get("use_optical", True)
        self.use_spl = tc.get("use_spl", False)
        self.spl_mode = tc.get("spl_mode", "histogram")  # histogram | points | both
        self.w = tc["loss_weights"]
        # single-photon loss schedule: off until spl_start_iter, then linear ramp to full weight
        self.spl_start_iter = tc.get("spl_start_iter", 0)
        self.spl_ramp_iters = tc.get("spl_ramp_iters", 0)
        self.smooth_eps = tc.get("normal_smooth_eps", 0.01)
        self.color_in_mask_only = tc.get("color_in_mask_only", False)
        self.fs_margin = tc.get("free_space_margin", 1.0)            # in units of the IRF sigma
        self.smooth_final = tc.get("normal_smooth_final", None)       # None = constant weight
        self.smooth_decay_start = tc.get("normal_smooth_decay_start", 0)
        self.mask_mode = tc.get("mask_mode", "bce")  # bce | positive_only | none
        self.iter_step = 0

        # ---------------- data
        dc = conf["dataset"]
        self.optical = None
        self.spl = None
        self.spl_points = None
        if self.use_optical:
            self.optical = OpticalDataset(dc["data_dir"], self.device, downscale=dc.get("downscale", 1),
                                          store_on_gpu=dc.get("store_on_gpu", True))
        if self.use_spl:
            if self.spl_mode in ("histogram", "both"):
                self.spl = SPLDataset(dc["data_dir"], self.device, spl_dir=dc.get("spl_dir", "spl"),
                                      signal_sample_ratio=dc.get("spl_signal_sample_ratio", 0.5))
            if self.spl_mode in ("points", "both"):
                sm = (self.optical or self.spl).scale_mat if (self.optical or self.spl) else \
                    np.load(os.path.join(dc["data_dir"], dc.get("spl_dir", "spl"), "cameras_spl.npz"))["scale_mat_0"]
                self.spl_points = SPLPointDataset(os.path.join(dc["data_dir"], dc.get("spl_dir", "spl"), "points.ply"),
                                                  sm, self.device)
        if self.optical is not None and not self.optical.has_mask and self.mask_mode != "none":
            # without masks every pixel would read as "object" -> switch the mask loss off
            logging.warning("no masks found: mask loss disabled (train.mask_mode -> none)")
            self.mask_mode = "none"
        ref = self.optical if self.optical is not None else self.spl
        self.scale_mat = ref.scale_mat if ref is not None else np.eye(4)
        if self.optical is not None and self.spl is not None:
            if not np.allclose(self.optical.scale_mat, self.spl.scale_mat, atol=1e-5):
                logging.warning("optical and SPL scale_mat differ! Both modalities must share one normalised frame.")

        # ---------------- networks
        mc = conf["model"]
        self.sdf_network = SDFNetwork(**mc["sdf_network"]).to(self.device)
        self.deviation_network = SingleVarianceNetwork(**mc["variance_network"]).to(self.device)
        params = list(self.sdf_network.parameters()) + list(self.deviation_network.parameters())
        self.color_network = None
        if self.use_optical:
            rn = dict(mc["rendering_network"])
            self.color_network = RenderingNetwork(n_images=self.optical.n_images, **rn).to(self.device)
            params += list(self.color_network.parameters())
        self.reflectivity_network = None
        self.spl_params = None
        if self.spl is not None:
            self.reflectivity_network = ReflectivityNetwork(**mc["reflectivity_network"]).to(self.device)
            sc = conf.get("spl", {})
            self.eta_init = sc.get("eta_init", None)      # calibrated photon budget, if known
            self.eta_prior_weight = sc.get("eta_prior_weight", 0.0)
            if self.eta_init is not None:
                init_eta = float(np.log(self.eta_init))
            else:
                init_eta = np.log(max(self.spl.mean_signal_photons, 1e-3) / 0.35)
            self.spl_params = SPLSensorParams(self.spl.n_views, init_log_eta=init_eta,
                                              init_log_bg=torch.log(self.spl.bg_init + 1e-6)).to(self.device)
            params += list(self.reflectivity_network.parameters()) + list(self.spl_params.parameters())
            self.range_falloff = conf.get("spl", {}).get("range_falloff", False)
            self.learn_bg = conf.get("spl", {}).get("learn_background", True)
            # geometry learns from photon timing only; the incidence-angle term does not back-propagate
            # into the normals (otherwise noisy counts carve facets that face the sensor)
            self.detach_cos = sc.get("detach_cos", False)
            if not sc.get("learn_eta", True):
                self.spl_params.log_eta.requires_grad_(False)
            if not self.learn_bg:
                self.spl_params.log_bg.requires_grad_(False)

        self.optimizer = torch.optim.Adam(params, lr=self.learning_rate)
        self.renderer = NeuSRenderer(self.sdf_network, self.deviation_network, self.color_network,
                                     self.reflectivity_network, **mc["neus_renderer"])
        self.background_rgb = torch.tensor(conf["train"].get("background_rgb", [0.0, 0.0, 0.0]),
                                           dtype=torch.float32, device=self.device)

        if is_continue:
            ckpts = sorted(glob(os.path.join(self.base_exp_dir, "checkpoints", "ckpt_*.pth")))
            if ckpts:
                self.load_checkpoint(ckpts[-1])

        if mode == "train":
            self.file_backup(conf)
        self.writer = None

    # ------------------------------------------------------------------ training
    def train(self):
        if SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=os.path.join(self.base_exp_dir, "logs"))
        self.update_learning_rate()
        res_step = self.end_iter - self.iter_step
        pbar = tqdm(range(res_step), dynamic_ncols=True)
        for _ in pbar:
            losses = {}
            total = 0.0
            cos_ratio = self.get_cos_anneal_ratio()

            # ---- optical branch (standard NeuS)
            if self.optical is not None and self.w.get("optical", 1.0) > 0:
                o, d, rgb, mask, img_idx = self.optical.gen_random_rays(self.batch_size)
                near, far = near_far_from_sphere(o, d)
                out = self.renderer.render(o, d, near, far, cos_anneal_ratio=cos_ratio, want_color=True, img_idx=img_idx)
                color = out["color"] + self.background_rgb * (1.0 - out["weight_sum"])
                if self.color_in_mask_only:  # ignore background pixels (glare / stray light are not modelled)
                    color_loss = ((color - rgb).abs() * mask).sum() / (mask.sum() * 3 + 1e-5)
                else:
                    color_loss = F.l1_loss(color, rgb)
                ws = out["weight_sum"].clip(1e-3, 1.0 - 1e-3)
                if self.mask_mode == "positive_only":
                    # only trust "there IS something here"; a 0 in the mask may just be an object too dark to
                    # segment (backlight / shadow), so free space is left to the colour + SPL evidence
                    pos = (mask > 0.5).float()
                    mask_loss = -(pos * torch.log(ws)).sum() / (pos.sum() + 1e-5)
                elif self.mask_mode == "none":
                    mask_loss = torch.zeros((), device=ws.device)
                else:
                    mask_loss = F.binary_cross_entropy(ws, mask.clip(0, 1))
                eik = out["gradient_error"]
                l_opt = color_loss + self.w["mask"] * mask_loss + self.w["eikonal"] * eik
                total = total + self.w.get("optical", 1.0) * l_opt
                psnr = 20.0 * torch.log10(1.0 / (((color - rgb) ** 2).mean()).sqrt().clamp(min=1e-8))
                losses.update(color=color_loss.item(), mask=mask_loss.item(), eik_opt=eik.item(), psnr=psnr.item(),
                              s_val=out["s_val"].mean().item())

            # ---- single-photon branch (transient histograms)
            surf_pts = []  # expected surface points, for the normal-smoothness prior
            w_spl = self.spl_weight()
            if self.optical is not None and self.w.get("optical", 1.0) > 0 and self.w.get("normal_smooth", 0) > 0:
                surf_pts.append(self._surface_points(o, d, out))
            if self.spl is not None and w_spl > 0:
                o, d, hist, edges, vidx, r_first = self.spl.gen_random_rays(self.spl_batch_size)
                near, far = near_far_from_sphere(o, d)
                out = self.renderer.render(o, d, near, far, cos_anneal_ratio=cos_ratio,
                                           want_color=False, want_reflectivity=True)
                cos_inc = out["cos_inc"].detach() if self.detach_cos else out["cos_inc"]
                lam, _ = render_transient(out["weights"], out["mid_z_vals"], out["dists"], out["rho"],
                                          cos_inc, edges, self.spl.sigma_irf_norm, self.spl_params.eta(),
                                          self.spl_params.bg(vidx)[:, None], range_falloff=self.range_falloff)
                dev = poisson_deviance(lam, hist)
                eik = out["gradient_error"]
                l_spl = dev + self.w["eikonal"] * eik
                # ---- free-space (line-of-sight) loss: the ray must be empty in front of the first
                # detected return, minus a margin of a few IRF widths
                if self.w.get("spl_free_space", 0) > 0:
                    det = torch.isfinite(r_first)
                    if det.any():
                        margin = self.fs_margin * self.spl.sigma_irf_norm + self.spl.bin_width_norm
                        before = out["mid_z_vals"] < (r_first - margin)[:, None]
                        l_fs = (out["weights"] * before.float()).sum(1)[det].mean()
                        l_spl = l_spl + self.w["spl_free_space"] * l_fs
                        losses.update(spl_fs=l_fs.item())
                if self.eta_init is not None and self.eta_prior_weight > 0:
                    l_spl = l_spl + self.eta_prior_weight * (self.spl_params.log_eta - float(np.log(self.eta_init))) ** 2
                total = total + w_spl * l_spl
                losses.update(spl_dev=dev.item(), eik_spl=eik.item(), eta=self.spl_params.eta().item(), w_spl=w_spl)
                if self.w.get("normal_smooth", 0) > 0:
                    surf_pts.append(self._surface_points(o, d, out))

            # ---- normal smoothness: n(x) ~ n(x + eps) on the surface (suppresses photon-noise bumps)
            if self.w.get("normal_smooth", 0) > 0 and surf_pts:
                x = torch.cat(surf_pts)
                if len(x) > 0:
                    l_sm = self.normal_smoothness(x)
                    w_sm = self.normal_smooth_weight()
                    total = total + w_sm * l_sm
                    losses.update(n_smooth=l_sm.item(), w_smooth=w_sm)

            # ---- photon point cloud: SDF should vanish on detected returns
            if self.spl_points is not None and self.w.get("spl_points", 0.0) > 0:
                pts = self.spl_points.sample(self.batch_size)
                l_pts = self.sdf_network.sdf(pts).abs().mean()
                total = total + self.w["spl_points"] * l_pts
                losses.update(spl_pts=l_pts.item())

            if not torch.is_tensor(total):  # no active loss term this iteration
                self.iter_step += 1
                self.update_learning_rate()
                continue
            self.optimizer.zero_grad()
            total.backward()
            self.optimizer.step()
            self.iter_step += 1

            if self.writer is not None:
                for k, v in losses.items():
                    self.writer.add_scalar(f"Loss/{k}", v, self.iter_step)
                self.writer.add_scalar("Loss/total", total.item(), self.iter_step)
            if self.iter_step % self.report_freq == 0:
                msg = " ".join(f"{k}={v:.4f}" for k, v in losses.items())
                pbar.set_description(f"it {self.iter_step} loss={total.item():.4f}")
                tqdm.write(f"[{self.iter_step}] total={total.item():.4f} {msg} lr={self.optimizer.param_groups[0]['lr']:.2e}")
            if self.iter_step % self.save_freq == 0:
                self.save_checkpoint()
            if self.iter_step % self.val_freq == 0:
                self.validate()
            if self.iter_step % self.val_mesh_freq == 0:
                self.validate_mesh(resolution=self.val_mesh_res)
            self.update_learning_rate()

    def normal_smooth_weight(self):
        """Constant, or linearly decayed from loss_weights.normal_smooth to train.normal_smooth_final
        between train.normal_smooth_decay_start and the last iteration."""
        w0 = self.w.get("normal_smooth", 0.0)
        wf = self.smooth_final
        if wf is None or self.iter_step <= self.smooth_decay_start:
            return w0
        prog = min(1.0, (self.iter_step - self.smooth_decay_start) / max(1, self.end_iter - self.smooth_decay_start))
        return w0 + (wf - w0) * prog

    def spl_weight(self):
        w = self.w.get("spl", 1.0)
        if self.optical is None:  # SPL-only: nothing else to train on, so no delayed start / ramp
            return w
        if self.iter_step < self.spl_start_iter:
            return 0.0
        if self.spl_ramp_iters > 0:
            w = w * min(1.0, (self.iter_step - self.spl_start_iter) / self.spl_ramp_iters)
        return w

    @staticmethod
    def _surface_points(o, d, out, min_opacity=0.5):
        ws = out["weight_sum"][:, 0]
        keep = ws > min_opacity
        depth = (out["depth"][:, 0] / ws.clamp(min=1e-4)).detach()
        return (o + d * depth[:, None])[keep].detach()

    def normal_smoothness(self, x):
        x2 = x + torch.randn_like(x) * self.smooth_eps
        g = self.sdf_network.gradient(torch.cat([x, x2]))
        n = F.normalize(g, dim=-1)
        n1, n2 = n[:len(x)], n[len(x):]
        return (n1 - n2).norm(dim=-1).mean()

    def get_cos_anneal_ratio(self):
        return 1.0 if self.anneal_end == 0 else min(1.0, self.iter_step / self.anneal_end)

    def update_learning_rate(self):
        if self.iter_step < self.warm_up_end:
            factor = self.iter_step / self.warm_up_end
        else:
            alpha = self.learning_rate_alpha
            progress = (self.iter_step - self.warm_up_end) / max(1, self.end_iter - self.warm_up_end)
            factor = (np.cos(np.pi * progress) + 1.0) * 0.5 * (1 - alpha) + alpha
        for g in self.optimizer.param_groups:
            g["lr"] = self.learning_rate * factor

    # ------------------------------------------------------------------ io
    def file_backup(self, conf):
        d = os.path.join(self.base_exp_dir, "recording")
        os.makedirs(d, exist_ok=True)
        for f in ["exp_runner.py"] + glob("models/*.py"):
            os.makedirs(os.path.join(d, os.path.dirname(f)), exist_ok=True)
            shutil.copyfile(f, os.path.join(d, f))
        with open(os.path.join(d, "config.yaml"), "w", encoding="utf-8") as fo:
            yaml.safe_dump(conf, fo, allow_unicode=True, sort_keys=False)

    def _state(self):
        st = {"sdf_network": self.sdf_network.state_dict(),
              "variance_network": self.deviation_network.state_dict(),
              "optimizer": self.optimizer.state_dict(), "iter_step": self.iter_step}
        if self.color_network is not None:
            st["color_network"] = self.color_network.state_dict()
        if self.reflectivity_network is not None:
            st["reflectivity_network"] = self.reflectivity_network.state_dict()
            st["spl_params"] = self.spl_params.state_dict()
        return st

    def save_checkpoint(self):
        d = os.path.join(self.base_exp_dir, "checkpoints")
        os.makedirs(d, exist_ok=True)
        torch.save(self._state(), os.path.join(d, f"ckpt_{self.iter_step:07d}.pth"))

    def load_checkpoint(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.sdf_network.load_state_dict(ck["sdf_network"])
        self.deviation_network.load_state_dict(ck["variance_network"])
        if self.color_network is not None and "color_network" in ck:
            self.color_network.load_state_dict(ck["color_network"])
        if self.reflectivity_network is not None and "reflectivity_network" in ck:
            self.reflectivity_network.load_state_dict(ck["reflectivity_network"])
            self.spl_params.load_state_dict(ck["spl_params"])
        try:
            self.optimizer.load_state_dict(ck["optimizer"])
        except Exception:
            logging.warning("optimizer state not loaded (config changed?)")
        self.iter_step = ck["iter_step"]
        print(f"loaded {path} (iter {self.iter_step})")

    # ------------------------------------------------------------------ validation
    def _render_chunks(self, o, d, want_color, want_refl, img_idx=None, chunk=None):
        chunk = chunk or self.batch_size
        keys = ["weight_sum", "depth", "normal"] + (["color"] if want_color else []) + (["reflectivity_map"] if want_refl else [])
        res = {k: [] for k in keys}
        for i in range(0, len(o), chunk):
            oo, dd = o[i:i + chunk], d[i:i + chunk]
            near, far = near_far_from_sphere(oo, dd)
            ii = None if img_idx is None else torch.full((len(oo),), img_idx, device=self.device, dtype=torch.long)
            with torch.no_grad():
                out = self.renderer.render(oo, dd, near, far, perturb_overwrite=0,
                                           cos_anneal_ratio=self.get_cos_anneal_ratio(),
                                           want_color=want_color, want_reflectivity=want_refl, img_idx=ii)
            for k in keys:
                res[k].append(out[k].detach())
        return {k: torch.cat(v) for k, v in res.items()}

    def validate(self, idx=-1, resolution_level=-1):
        rl = resolution_level if resolution_level > 0 else self.validate_resolution_level
        vdir = os.path.join(self.base_exp_dir, "validations")
        os.makedirs(vdir, exist_ok=True)
        if self.optical is not None:
            i = np.random.randint(self.optical.n_images) if idx < 0 else idx
            o, d = self.optical.gen_rays_at(i, rl)
            H, W = o.shape[:2]
            r = self._render_chunks(o.reshape(-1, 3), d.reshape(-1, 3), True, False, img_idx=i)
            col = r["color"] + self.background_rgb * (1 - r["weight_sum"])
            img = (col.reshape(H, W, 3).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            rot = torch.inverse(self.optical.poses[i, :3, :3])
            n = (rot[None] @ r["normal"][..., None])[..., 0]
            nimg = ((n.reshape(H, W, 3).cpu().numpy() * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
            gt = self.optical.image_at(i, rl)
            cv2.imwrite(os.path.join(vdir, f"{self.iter_step:07d}_opt_{i:03d}.png"),
                        cv2.cvtColor(np.concatenate([img, gt, nimg], 1), cv2.COLOR_RGB2BGR))
        if self.spl is not None:
            v = np.random.randint(self.spl.n_views) if idx < 0 else idx % self.spl.n_views
            o, d, hist, edges, vidx, _ = self.spl.rays_of_view(v)
            r = self._render_chunks(o, d, False, True)
            H, W = self.spl.H, self.spl.W
            depth = (r["depth"] / r["weight_sum"].clamp(min=1e-4)).reshape(H, W).cpu().numpy()
            occ = r["weight_sum"].reshape(H, W).cpu().numpy()
            refl = r["reflectivity_map"].reshape(H, W).cpu().numpy()
            # classical depth: peak bin of the measured histogram
            h = hist.clamp(min=0)
            pk = h.argmax(-1)
            centres = 0.5 * (edges[:, 1:] + edges[:, :-1])
            peak_depth = torch.gather(centres, 1, pk[:, None]).reshape(H, W).cpu().numpy()
            sig = self.spl.signal_mask[v].cpu().numpy()
            lo, hi = np.percentile(peak_depth[sig], [1, 99]) if sig.any() else (depth.min(), depth.max())

            def cm(x, m):
                x = ((x - lo) / max(hi - lo, 1e-6)).clip(0, 1)
                c = cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                c[~m] = 0
                return c
            pred = cm(depth, occ > 0.5)
            meas = cm(peak_depth, sig)
            rimg = cv2.cvtColor((refl.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            big = np.concatenate([pred, meas, rimg], 1)
            big = cv2.resize(big, (big.shape[1] * 4, big.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(vdir, f"{self.iter_step:07d}_spl_{v:03d}.png"), big)

    def validate_mesh(self, world_space=True, resolution=256, threshold=0.0):
        d = os.path.join(self.base_exp_dir, "meshes")
        os.makedirs(d, exist_ok=True)
        bmin = np.array(self.conf["general"].get("bbox_min", [-1.0, -1.0, -1.0]), np.float32)
        bmax = np.array(self.conf["general"].get("bbox_max", [1.0, 1.0, 1.0]), np.float32)
        mesh = extract_mesh(lambda p: self.sdf_network.sdf(p), bmin, bmax, resolution, threshold, self.device)
        if mesh is None:
            print("[mesh] no zero level set found")
            return None
        if world_space:
            mesh.apply_transform(self.scale_mat)
        path = os.path.join(d, f"{self.iter_step:07d}{'_world' if world_space else ''}.ply")
        mesh.export(path)
        print(f"[mesh] saved {path} ({len(mesh.vertices)} v, {len(mesh.faces)} f)")
        return path

    def render_all(self):
        if self.optical is not None:
            for i in range(self.optical.n_images):
                self.validate(idx=i, resolution_level=1)


def main():
    torch.set_default_dtype(torch.float32)
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", type=str, default="confs/sat_fusion.yaml")
    parser.add_argument("--case", type=str, default="toy_sat")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "validate_mesh", "validate", "render"])
    parser.add_argument("--is_continue", action="store_true")
    parser.add_argument("--mcube_res", type=int, default=512)
    parser.add_argument("--mcube_threshold", type=float, default=0.0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.end_iter=1000")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    device = "cpu" if (args.cpu or not torch.cuda.is_available()) else f"cuda:{args.gpu}"
    conf = load_conf(args.conf, args.case, args.set)
    seed = conf.get("general", {}).get("seed", None)
    if seed is not None:  # reproducible runs / repeated runs with different seeds
        import random
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        logging.info(f"random seed = {seed}")
    runner = Runner(conf, args.mode, args.is_continue, device)
    if args.mode == "train":
        runner.train()
        runner.validate_mesh(resolution=args.mcube_res, threshold=args.mcube_threshold)
    elif args.mode == "validate_mesh":
        runner.validate_mesh(resolution=args.mcube_res, threshold=args.mcube_threshold)
    elif args.mode == "validate":
        runner.validate()
    elif args.mode == "render":
        runner.render_all()


if __name__ == "__main__":
    main()
