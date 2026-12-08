"""M3 — Tokenisation 3D spatio-spectrale de SpectralGPT (Sec. II-C, II-D, II-H).

Méthode publiée :
  * x in R^{H x W x D} découpé en tokens 3D non chevauchants p x p x k -> (H/p)·(W/p)·(D/k) tokens.
    Réglage de l'article : 8x8x3 ; ex. 96x96x12 -> 12x12x4 tokens.
  * Projection linéaire PARTAGÉE E_s (ici Conv3d(1, D, (k,p,p), stride=(k,p,p)) = projection linéaire de chaque cube),
    + deux embeddings de position appris : un spatial, un spectral (Sec. II-H).
Non précisé dans le texte : comment les deux embeddings sont combinés ; on les SOMME (convention de [29] MAE-ST) --
c'est une hypothèse d'implémentation.
ADAPTATIONS (non publiées) :
  * k doit diviser C=310 (310 = 2·5·31) : k in {2, 5, 10, 31}. Sinon ValueError (pas de padding silencieux).
  * p=1 par défaut (un token par pixel et par groupe de k bandes) pour garder la résolution pixel ; l'embedding
    spatial n'est créé que si `spatial_size=(H, W)` est fourni (nécessaire si p>1).
  * Init des embeddings appris : trunc_normal(std=0.02) (hypothèse).
  * Le pré-entraînement MAE (masquage 90 %, décodeur, perte multi-cible Éq. 3) n'est PAS implémenté ici.
Sortie : (B, h, w, S, D), S = C/k, pos = longueur d'onde moyenne des k bandes de chaque token.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import SpectralEmbedder


class SpectralGPTEmbedding(SpectralEmbedder):
    def __init__(self, wavelengths, dim: int = 64, p: int = 1, k: int = 10, spatial_size=None):
        super().__init__()
        wl = torch.as_tensor(np.asarray(wavelengths), dtype=torch.float32)
        C = wl.numel()
        if C % k != 0:
            divs = [d for d in range(1, C + 1) if C % d == 0]
            raise ValueError(f"k={k} ne divise pas C={C}. Diviseurs possibles : {divs}")
        S = C // k
        self.n_bands, self.n_tokens, self.dim, self.patch, self.k = C, S, dim, p, k
        self._register_pos(wl.view(S, k).mean(1))
        self.proj = nn.Conv3d(1, dim, kernel_size=(k, p, p), stride=(k, p, p))
        self.spectral_pos = nn.Parameter(torch.zeros(S, dim))
        nn.init.trunc_normal_(self.spectral_pos, std=0.02)
        if spatial_size is not None:
            H, W = spatial_size
            if H % p or W % p:
                raise ValueError("spatial_size doit être multiple de p")
            self.spatial_shape = (H // p, W // p)
            self.spatial_pos = nn.Parameter(torch.zeros((H // p) * (W // p), dim))
            nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        else:
            self.spatial_shape = None
            self.register_parameter("spatial_pos", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        z = self.proj(x.unsqueeze(1))                 # (B, D, S, h, w)
        t = z.permute(0, 3, 4, 2, 1)                  # (B, h, w, S, D)
        t = t + self.spectral_pos                     # (S, D) en broadcast
        if self.spatial_pos is not None:
            h, w = t.shape[1], t.shape[2]
            if (h, w) != self.spatial_shape:
                raise ValueError(f"grille de tokens {(h, w)} != spatial_size/p = {self.spatial_shape}")
            t = t + self.spatial_pos.view(1, h, w, 1, self.dim)
        return t
