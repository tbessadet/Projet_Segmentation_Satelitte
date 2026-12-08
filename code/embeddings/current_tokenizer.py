"""M0 — Tokenisation ACTUELLE du projet (référence), extraite de `SpectralEncoder` (modeles/train_semseg.py).

Ce n'est pas une méthode d'article : c'est la référence à battre. Elle reproduit exactement :
    jetons = Conv1d(1, D, kernel=k, stride=k) appliqué au spectre de chaque pixel (k bandes voisines -> 1 jeton),
    puis LayerNorm + encodage sinusoïdal de la longueur d'onde moyenne du jeton.
(La couche TransformerEncoder `mix` et le pooling LTAE restent dans SpectralBackbone.)

Remarque : avec p=1 c'est la tokenisation 1x1xk de SpectralGPT (Sec. II-C/II-H : projection linéaire partagée),
mais avec un encodage de position sinusoïdal fixe basé sur la longueur d'onde au lieu d'embeddings appris.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .base import SpectralEmbedder, sincos_encoding


class CurrentTokenizer(SpectralEmbedder):
    def __init__(self, wavelengths, dim: int = 64, k: int = 10, T: float = 1000.0):
        super().__init__()
        wl = torch.as_tensor(np.asarray(wavelengths), dtype=torch.float32)
        C = wl.numel()
        if C // k == 0:
            raise ValueError("k trop grand pour le nombre de bandes")
        self.n_bands, self.k, self.dim, self.patch, self.T = C, k, dim, 1, T
        self.n_tokens = C // k          # bandes en excès (C % k) ignorées, comme dans le code d'origine
        self._register_pos(F.avg_pool1d(wl[None, None], k, k)[0, 0])
        self.tok = nn.Conv1d(1, dim, kernel_size=k, stride=k)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        B, C, H, W = x.shape
        s = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
        t = self.tok(s).transpose(1, 2)                                   # (BHW, S, D)
        t = self.norm(t) + sincos_encoding(self.pos, self.dim, self.T)    # (S, D) en broadcast
        return t.reshape(B, H, W, self.n_tokens, self.dim)
