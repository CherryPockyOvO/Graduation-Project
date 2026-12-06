"""Neural fields.

SDFNetwork / RenderingNetwork / SingleVarianceNetwork follow NeuS (Wang et al., NeurIPS 2021).
ReflectivityNetwork is new: it predicts the surface reflectivity at the laser wavelength,
used by the single-photon (SPL) transient renderer.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedder import get_embedder


class SDFNetwork(nn.Module):
    def __init__(self, d_in=3, d_out=257, d_hidden=256, n_layers=8, skip_in=(4,),
                 multires=6, bias=0.5, scale=1.0, geometric_init=True, weight_norm=True,
                 inside_outside=False):
        super().__init__()
        dims = [d_in] + [d_hidden] * n_layers + [d_out]
        self.embed_fn = None
        if multires > 0:
            self.embed_fn, input_ch = get_embedder(multires, input_dims=d_in)
            dims[0] = input_ch
        self.num_layers = len(dims)
        self.skip_in = skip_in
        self.scale = scale

        for l in range(self.num_layers - 1):
            out_dim = dims[l + 1] - dims[0] if (l + 1) in self.skip_in else dims[l + 1]
            lin = nn.Linear(dims[l], out_dim)
            if geometric_init:
                if l == self.num_layers - 2:
                    sign = -1.0 if inside_outside else 1.0
                    nn.init.normal_(lin.weight, mean=sign * np.sqrt(np.pi) / np.sqrt(dims[l]), std=1e-4)
                    nn.init.constant_(lin.bias, -sign * bias)
                elif multires > 0 and l == 0:
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.constant_(lin.weight[:, 3:], 0.0)
                    nn.init.normal_(lin.weight[:, :3], 0.0, np.sqrt(2) / np.sqrt(out_dim))
                elif multires > 0 and l in self.skip_in:
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
                    nn.init.constant_(lin.weight[:, -(dims[0] - 3):], 0.0)
                else:
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
            if weight_norm:
                lin = nn.utils.parametrizations.weight_norm(lin)
            setattr(self, "lin" + str(l), lin)
        self.activation = nn.Softplus(beta=100)

    def forward(self, inputs):
        inputs = inputs * self.scale
        if self.embed_fn is not None:
            inputs = self.embed_fn(inputs)
        x = inputs
        for l in range(self.num_layers - 1):
            lin = getattr(self, "lin" + str(l))
            if l in self.skip_in:
                x = torch.cat([x, inputs], 1) / np.sqrt(2)
            x = lin(x)
            if l < self.num_layers - 2:
                x = self.activation(x)
        return torch.cat([x[:, :1] / self.scale, x[:, 1:]], dim=-1)

    def sdf(self, x):
        return self.forward(x)[:, :1]

    def gradient(self, x):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True) if not x.requires_grad else x
            y = self.sdf(x)
            d_output = torch.ones_like(y, requires_grad=False)
            gradients = torch.autograd.grad(outputs=y, inputs=x, grad_outputs=d_output,
                                            create_graph=True, retain_graph=True, only_inputs=True)[0]
        return gradients


class RenderingNetwork(nn.Module):
    """Optical radiance c(x, n, v, feat[, appearance code])."""

    def __init__(self, d_feature=256, d_in=9, d_out=3, d_hidden=256, n_layers=4,
                 weight_norm=True, multires_view=4, squeeze_out=True, n_images=0, appearance_dim=0):
        super().__init__()
        self.squeeze_out = squeeze_out
        self.appearance_dim = appearance_dim
        dims = [d_in + d_feature + appearance_dim] + [d_hidden] * n_layers + [d_out]
        self.embedview_fn = None
        if multires_view > 0:
            self.embedview_fn, input_ch = get_embedder(multires_view)
            dims[0] += input_ch - 3
        self.num_layers = len(dims)
        for l in range(self.num_layers - 1):
            lin = nn.Linear(dims[l], dims[l + 1])
            if weight_norm:
                lin = nn.utils.parametrizations.weight_norm(lin)
            setattr(self, "lin" + str(l), lin)
        self.relu = nn.ReLU()
        # Per-image appearance embedding (NeRF-W style) to absorb changing sun illumination /
        # exposure between optical images. Disabled when appearance_dim == 0.
        if appearance_dim > 0 and n_images > 0:
            self.appearance = nn.Embedding(n_images, appearance_dim)
            nn.init.zeros_(self.appearance.weight)
        else:
            self.appearance = None

    def forward(self, points, normals, view_dirs, feature_vectors, img_idx=None):
        if self.embedview_fn is not None:
            view_dirs = self.embedview_fn(view_dirs)
        parts = [points, view_dirs, normals, feature_vectors]
        if self.appearance is not None:
            if img_idx is None:
                code = torch.zeros(points.shape[0], self.appearance_dim, device=points.device)
            else:
                code = self.appearance(img_idx)
            parts.append(code)
        x = torch.cat(parts, dim=-1)
        for l in range(self.num_layers - 1):
            x = getattr(self, "lin" + str(l))(x)
            if l < self.num_layers - 2:
                x = self.relu(x)
        return torch.sigmoid(x) if self.squeeze_out else x


class ReflectivityNetwork(nn.Module):
    """Laser-wavelength reflectivity rho(x, feat) in (0, 1).

    The SPL system is monostatic (transmitter and receiver co-located), so the view
    direction equals the illumination direction; the geometric cos term is applied
    explicitly in the transient renderer, hence this net is view-independent.
    """

    def __init__(self, d_feature=256, d_hidden=128, n_layers=2, multires=0):
        super().__init__()
        self.embed_fn, d_pts = get_embedder(multires)
        dims = [d_pts + d_feature] + [d_hidden] * n_layers + [1]
        layers = []
        for l in range(len(dims) - 1):
            layers.append(nn.Linear(dims[l], dims[l + 1]))
            if l < len(dims) - 2:
                layers.append(nn.ReLU())
        self.mlp = nn.Sequential(*layers)
        nn.init.constant_(self.mlp[-1].bias, 0.0)  # sigmoid(0) = 0.5 at start

    def forward(self, points, feature_vectors):
        x = torch.cat([self.embed_fn(points), feature_vectors], -1)
        return torch.sigmoid(self.mlp(x))


class SingleVarianceNetwork(nn.Module):
    def __init__(self, init_val=0.3):
        super().__init__()
        self.register_parameter("variance", nn.Parameter(torch.tensor(init_val)))

    def forward(self, x):
        return torch.ones([len(x), 1], device=x.device) * torch.exp(self.variance * 10.0)


class SPLSensorParams(nn.Module):
    """Learnable global photon-count scale (eta) and per-view background level.

    lambda_k = eta * sum_i (w_i * rho_i * cos_i * IRF_ik) + b_view
    Both are stored in log space to stay positive.
    """

    def __init__(self, n_views, init_log_eta=0.0, init_log_bg=None):
        super().__init__()
        self.log_eta = nn.Parameter(torch.tensor(float(init_log_eta)))
        if init_log_bg is None:
            init_log_bg = torch.full((n_views,), -5.0)
        self.log_bg = nn.Parameter(torch.as_tensor(init_log_bg, dtype=torch.float32).clone())

    def eta(self):
        return torch.exp(self.log_eta)

    def bg(self, view_idx):
        return torch.exp(self.log_bg[view_idx])
