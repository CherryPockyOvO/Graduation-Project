"""Positional encoding (NeRF / NeuS style)."""
import torch


class Embedder:
    def __init__(self, input_dims=3, multires=6, include_input=True, log_sampling=True):
        self.input_dims = input_dims
        self.include_input = include_input
        max_freq = multires - 1
        n_freqs = multires
        if log_sampling:
            self.freq_bands = 2.0 ** torch.linspace(0.0, max_freq, n_freqs)
        else:
            self.freq_bands = torch.linspace(2.0 ** 0.0, 2.0 ** max_freq, n_freqs)
        self.out_dim = (input_dims if include_input else 0) + input_dims * 2 * n_freqs

    def embed(self, x):
        out = [x] if self.include_input else []
        for f in self.freq_bands:
            out.append(torch.sin(x * f))
            out.append(torch.cos(x * f))
        return torch.cat(out, -1)


def get_embedder(multires, input_dims=3):
    """Returns (embed_fn, out_dim). multires<=0 -> identity."""
    if multires <= 0:
        return (lambda x: x), input_dims
    e = Embedder(input_dims=input_dims, multires=multires)
    return e.embed, e.out_dim
