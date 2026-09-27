"""Compact nonnegative Top-K SAE with unit-norm decoder atoms."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class TopKSAE(nn.Module):
    def __init__(self, d_in: int = 1024, expansion: int = 4, k: int = 32):
        super().__init__()
        self.k = k
        self.d_in = d_in
        self.d_latent = d_in * expansion
        self.encoder = nn.Linear(d_in, self.d_latent)
        self.decoder = nn.Linear(self.d_latent, d_in, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_in))
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(torch.randn(d_in, self.d_latent), dim=0))
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.encoder(x - self.bias))
        values, indices = torch.topk(h, self.k, dim=-1, sorted=False)
        return torch.zeros_like(h).scatter_(-1, indices, values)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decoder(z) + self.bias, z

    @torch.no_grad()
    def normalize_decoder(self):
        self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))

    @torch.no_grad()
    def project_decoder_gradient(self):
        w = self.decoder.weight
        g = w.grad
        if g is not None:
            g.sub_(w * (g * w).sum(dim=0, keepdim=True))
