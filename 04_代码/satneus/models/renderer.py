"""NeuS volume renderer (no NeRF++ background: satellites are imaged against dark space).

Besides colour, the renderer exposes per-sample weights, ranges, normals and laser
reflectivity, which the single-photon transient model (models/transient.py) consumes.
"""
import torch
import torch.nn.functional as F


def sample_pdf(bins, weights, n_samples, det=False):
    weights = weights + 1e-5
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    if det:
        u = torch.linspace(0.0 + 0.5 / n_samples, 1.0 - 0.5 / n_samples, steps=n_samples, device=bins.device)
        u = u.expand(list(cdf.shape[:-1]) + [n_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [n_samples], device=bins.device)
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)
    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    return bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])


def near_far_from_sphere(rays_o, rays_d, radius=1.0):
    a = torch.sum(rays_d ** 2, dim=-1, keepdim=True)
    b = 2.0 * torch.sum(rays_o * rays_d, dim=-1, keepdim=True)
    mid = -b / (2.0 * a)
    near = (mid - radius).clamp(min=1e-3)
    far = mid + radius
    return near, far


class NeuSRenderer:
    def __init__(self, sdf_network, deviation_network, color_network=None, reflectivity_network=None,
                 n_samples=64, n_importance=64, up_sample_steps=4, perturb=1.0):
        self.sdf_network = sdf_network
        self.deviation_network = deviation_network
        self.color_network = color_network
        self.reflectivity_network = reflectivity_network
        self.n_samples = n_samples
        self.n_importance = n_importance
        self.up_sample_steps = up_sample_steps
        self.perturb = perturb

    # ------------------------------------------------------------------ hierarchical sampling
    def up_sample(self, rays_o, rays_d, z_vals, sdf, n_importance, inv_s):
        batch_size, n_samples = z_vals.shape
        pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., :, None]
        radius = torch.linalg.norm(pts, ord=2, dim=-1)
        inside_sphere = (radius[:, :-1] < 1.0) | (radius[:, 1:] < 1.0)
        sdf = sdf.reshape(batch_size, n_samples)
        prev_sdf, next_sdf = sdf[:, :-1], sdf[:, 1:]
        prev_z, next_z = z_vals[:, :-1], z_vals[:, 1:]
        mid_sdf = (prev_sdf + next_sdf) * 0.5
        cos_val = (next_sdf - prev_sdf) / (next_z - prev_z + 1e-5)
        prev_cos_val = torch.cat([torch.zeros([batch_size, 1], device=z_vals.device), cos_val[:, :-1]], dim=-1)
        cos_val = torch.stack([prev_cos_val, cos_val], dim=-1)
        cos_val, _ = torch.min(cos_val, dim=-1)
        cos_val = cos_val.clip(-1e3, 0.0) * inside_sphere
        dist = next_z - prev_z
        prev_esti_sdf = mid_sdf - cos_val * dist * 0.5
        next_esti_sdf = mid_sdf + cos_val * dist * 0.5
        prev_cdf = torch.sigmoid(prev_esti_sdf * inv_s)
        next_cdf = torch.sigmoid(next_esti_sdf * inv_s)
        alpha = (prev_cdf - next_cdf + 1e-5) / (prev_cdf + 1e-5)
        weights = alpha * torch.cumprod(
            torch.cat([torch.ones([batch_size, 1], device=z_vals.device), 1.0 - alpha + 1e-7], -1), -1)[:, :-1]
        return sample_pdf(z_vals, weights, n_importance, det=True).detach()

    def cat_z_vals(self, rays_o, rays_d, z_vals, new_z_vals, sdf, last=False):
        batch_size, n_samples = z_vals.shape
        _, n_importance = new_z_vals.shape
        pts = rays_o[:, None, :] + rays_d[:, None, :] * new_z_vals[..., :, None]
        z_vals = torch.cat([z_vals, new_z_vals], dim=-1)
        z_vals, index = torch.sort(z_vals, dim=-1)
        if not last:
            new_sdf = self.sdf_network.sdf(pts.reshape(-1, 3)).reshape(batch_size, n_importance)
            sdf = torch.cat([sdf, new_sdf], dim=-1)
            xx = torch.arange(batch_size, device=z_vals.device)[:, None].expand(batch_size, n_samples + n_importance).reshape(-1)
            index = index.reshape(-1)
            sdf = sdf[(xx, index)].reshape(batch_size, n_samples + n_importance)
        return z_vals, sdf

    # ------------------------------------------------------------------ core
    def render_core(self, rays_o, rays_d, z_vals, sample_dist, cos_anneal_ratio=0.0,
                    want_color=True, want_reflectivity=False, img_idx=None):
        batch_size, n_samples = z_vals.shape
        dists = z_vals[..., 1:] - z_vals[..., :-1]
        dists = torch.cat([dists, sample_dist.expand(batch_size, 1)], -1)
        mid_z_vals = z_vals + dists * 0.5

        pts = rays_o[:, None, :] + rays_d[:, None, :] * mid_z_vals[..., :, None]
        dirs = rays_d[:, None, :].expand(pts.shape)
        pts = pts.reshape(-1, 3)
        dirs = dirs.reshape(-1, 3)

        training = torch.is_grad_enabled()
        with torch.enable_grad():  # normals are needed even at validation time
            pts = pts.detach().requires_grad_(True)
            sdf_nn_output = self.sdf_network(pts)
            sdf = sdf_nn_output[:, :1]
            feature_vector = sdf_nn_output[:, 1:]
            gradients = torch.autograd.grad(sdf, pts, torch.ones_like(sdf), create_graph=training,
                                            retain_graph=True)[0]
        if not training:
            sdf, feature_vector, gradients = sdf.detach(), feature_vector.detach(), gradients.detach()

        inv_s = self.deviation_network(torch.zeros([1, 3], device=pts.device))[:, :1].clip(1e-6, 1e6)
        inv_s = inv_s.expand(batch_size * n_samples, 1)

        true_cos = (dirs * gradients).sum(-1, keepdim=True)
        iter_cos = -(F.relu(-true_cos * 0.5 + 0.5) * (1.0 - cos_anneal_ratio) + F.relu(-true_cos) * cos_anneal_ratio)
        estimated_next_sdf = sdf + iter_cos * dists.reshape(-1, 1) * 0.5
        estimated_prev_sdf = sdf - iter_cos * dists.reshape(-1, 1) * 0.5
        prev_cdf = torch.sigmoid(estimated_prev_sdf * inv_s)
        next_cdf = torch.sigmoid(estimated_next_sdf * inv_s)
        p = prev_cdf - next_cdf
        c = prev_cdf
        alpha = ((p + 1e-5) / (c + 1e-5)).reshape(batch_size, n_samples).clip(0.0, 1.0)

        pts_norm = torch.linalg.norm(pts, ord=2, dim=-1, keepdim=True).reshape(batch_size, n_samples)
        inside_sphere = (pts_norm < 1.0).float().detach()
        relax_inside_sphere = (pts_norm < 1.2).float().detach()
        alpha = alpha * inside_sphere  # nothing exists outside the unit sphere (empty space)

        weights = alpha * torch.cumprod(
            torch.cat([torch.ones([batch_size, 1], device=alpha.device), 1.0 - alpha + 1e-7], -1), -1)[:, :-1]
        weights_sum = weights.sum(dim=-1, keepdim=True)

        out = {
            "weights": weights,
            "weight_sum": weights_sum,
            "mid_z_vals": mid_z_vals,
            "dists": dists,
            "depth": (weights * mid_z_vals).sum(-1, keepdim=True),
            "s_val": (1.0 / inv_s).reshape(batch_size, n_samples).mean(dim=-1, keepdim=True),
            "inside_sphere": inside_sphere,
        }
        normals = F.normalize(gradients, dim=-1)
        out["normal"] = (normals.reshape(batch_size, n_samples, 3) * weights[..., None]).sum(1)

        if want_color and self.color_network is not None:
            if img_idx is not None:
                img_idx = img_idx[:, None].expand(batch_size, n_samples).reshape(-1)
            sampled_color = self.color_network(pts, gradients, dirs, feature_vector, img_idx).reshape(batch_size, n_samples, 3)
            out["color"] = (sampled_color * weights[:, :, None]).sum(dim=1)

        if want_reflectivity and self.reflectivity_network is not None:
            rho = self.reflectivity_network(pts, feature_vector).reshape(batch_size, n_samples)
            # monostatic lidar: incidence angle = angle between -ray and normal
            cos_inc = F.relu(-(dirs * normals).sum(-1)).reshape(batch_size, n_samples)
            out["rho"] = rho
            out["cos_inc"] = cos_inc
            out["reflectivity_map"] = (weights * rho).sum(-1, keepdim=True)

        gradient_error = (torch.linalg.norm(gradients.reshape(batch_size, n_samples, 3), ord=2, dim=-1) - 1.0) ** 2
        out["gradient_error"] = (relax_inside_sphere * gradient_error).sum() / (relax_inside_sphere.sum() + 1e-5)
        return out

    def render(self, rays_o, rays_d, near, far, perturb_overwrite=-1, cos_anneal_ratio=0.0,
               want_color=True, want_reflectivity=False, img_idx=None):
        batch_size = len(rays_o)
        device = rays_o.device
        sample_dist = (far - near) / self.n_samples  # [B,1]
        z_vals = torch.linspace(0.0, 1.0, self.n_samples, device=device)
        z_vals = near + (far - near) * z_vals[None, :]

        perturb = self.perturb if perturb_overwrite < 0 else perturb_overwrite
        if perturb > 0:
            t_rand = torch.rand([batch_size, 1], device=device) - 0.5
            z_vals = z_vals + t_rand * sample_dist

        if self.n_importance > 0:
            with torch.no_grad():
                pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., :, None]
                sdf = self.sdf_network.sdf(pts.reshape(-1, 3)).reshape(batch_size, self.n_samples)
                for i in range(self.up_sample_steps):
                    new_z_vals = self.up_sample(rays_o, rays_d, z_vals, sdf,
                                                self.n_importance // self.up_sample_steps, 64 * 2 ** i)
                    z_vals, sdf = self.cat_z_vals(rays_o, rays_d, z_vals, new_z_vals, sdf,
                                                  last=(i + 1 == self.up_sample_steps))

        return self.render_core(rays_o, rays_d, z_vals, sample_dist, cos_anneal_ratio=cos_anneal_ratio,
                                want_color=want_color, want_reflectivity=want_reflectivity, img_idx=img_idx)
