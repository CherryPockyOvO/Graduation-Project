"""Differentiable single-photon (SPAD / Geiger-mode) transient rendering.

Forward model for one SPL pixel (ray) in the low-flux regime (no pile-up):

    lambda_k = eta * sum_i  w_i * rho_i * cos_i * P_ik   +   b_view

  w_i      NeuS rendering weight of sample i (probability the photon is returned there)
  rho_i    laser reflectivity (ReflectivityNetwork)
  cos_i    cos of incidence angle (monostatic: angle between -ray and surface normal)
  P_ik     fraction of the system IRF (Gaussian, sigma_irf) centred at range r_i that falls
           into range bin k.  The sample interval width is folded into the Gaussian
           (variance += dz^2/12) so that coarse samples still spread mass correctly.
  eta      global photon budget (laser energy x optics x detector efficiency x #pulses)
  b_view   ambient + dark-count background per bin (per view)

Observed counts h_k ~ Poisson(lambda_k).  We minimise the Poisson deviance.

All ranges here are in the NORMALISED NeuS frame (metric range / scale), i.e. the
range axis is the same z axis along which the renderer samples.  Time -> range: r = c*t/2.
"""
import math
import torch


def render_transient(weights, mid_z, dists, rho, cos_inc, bin_edges, sigma_irf, eta, bg,
                     range_falloff=False):
    """
    weights, mid_z, dists, rho, cos_inc : [B, N]
    bin_edges : [B, K+1] range bin edges (normalised units) for each ray
    sigma_irf : float, IRF std in normalised range units
    eta       : scalar tensor
    bg        : [B, 1] background counts per bin
    returns lambda [B, K], signal part [B, K]
    """
    amp = weights * rho * cos_inc
    if range_falloff:
        # 1/r^2 radiometric falloff, relative to the mean range of the batch (keeps eta O(1))
        r_ref = mid_z.detach().mean()
        amp = amp * (r_ref / mid_z.clamp(min=1e-3)) ** 2
    sigma = torch.sqrt(sigma_irf ** 2 + dists.detach() ** 2 / 12.0)  # [B,N]
    x = (bin_edges[:, None, :] - mid_z[:, :, None]) / (sigma[:, :, None] * math.sqrt(2.0))  # [B,N,K+1]
    cdf = 0.5 * (1.0 + torch.erf(x))
    p = cdf[..., 1:] - cdf[..., :-1]  # [B,N,K]
    signal = eta * torch.einsum("bn,bnk->bk", amp, p)
    return signal + bg, signal


def poisson_deviance(lam, h, eps=1e-8):
    """Poisson deviance  2*sum[h*log(h/lam) - (h - lam)], normalised by number of photons.
    Equals the Poisson NLL up to a constant; it is >= 0 and = 0 at a perfect fit.
    Bins with h < 0 are treated as 'not recorded' (outside the range gate) and ignored."""
    valid = (h >= 0).float()
    h = h.clamp(min=0)
    lam = lam.clamp(min=eps)
    term = torch.where(h > 0, h * torch.log((h + eps) / lam), torch.zeros_like(h)) - (h - lam)
    return 2.0 * (term * valid).sum() / (h.sum() + 1.0)


def histogram_peak_range(hist, bin_edges, bg=None):
    """Classical estimate: centre of the max bin (after optional background removal)."""
    if bg is not None:
        hist = hist - bg
    k = hist.argmax(-1, keepdim=True)
    centres = 0.5 * (bin_edges[..., 1:] + bin_edges[..., :-1])
    return torch.gather(centres, -1, k)
