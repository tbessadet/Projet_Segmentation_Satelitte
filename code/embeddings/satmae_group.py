"""M2 — SatMAE « Group Channels » + encodage spectral de groupe (SatMAE, Sec. 4.2 ; A.3.3 ; Fig. 2 bas).

Méthode publiée :
  * C canaux -> G groupes de bandes ; un patch embedding SÉPARÉ f_pj : R^{P²·g_j} -> R^D par groupe ;
    tokens (B, L, D) par groupe, concaténés -> G·L tokens.
  * Encodage de position = concat[x, y, groupe] (somme de dimension D), ajouté aux tokens ; encodage de groupe
    g_{k_g,i} = Encode(k_g, i) (Éq. 3), sinus/cosinus Ω=10000 (Éq. 1). A.3.3 (ViT-L, D=1024) : 768 pour la position
    spatiale, 256 pour le groupe.
  * Groupes publiés pour Sentinel-2 : {B2,B3,B4,B8}, {B5,B6,B7,B8A}, {B11,B12} (résolution + longueur d'onde voisines).
    Un groupe par canal : mémoire excessive et NaN (A.3.3).
ADAPTATIONS (non publiées) :
  * Groupes = intervalles de longueurs d'onde (DEFAULT_EDGES_UM, choix du projet) : le capteur Toulouse n'a qu'une
    résolution, le critère « résolution » de l'article ne s'applique pas.
  * patch=1 (par défaut) : un token par pixel et par groupe, pour garder la résolution pixel du pipeline (article : P=8).
  * spatial_pos=False (par défaut) : pas d'encodage x,y (inutile/gênant en 1x1) ; l'encodage de groupe occupe alors
    les D dimensions. spatial_pos=True reproduit le découpage [x, y, groupe] (3/8, 3/8, 1/4 de D).
  * d dans Éq. (1) interprété comme la dimension de l'encodage (convention MAE).
  * Ici le « pré-entraînement MAE » n'est PAS implémenté : l'embedding est appris de bout en bout avec la tâche aval.
Sortie : (B, h, w, G, D), pos = longueur d'onde moyenne de chaque groupe (échelle pipeline).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from .base import SpectralEmbedder, sincos_encoding, validate_groups


class SatMAEGroupEmbedding(SpectralEmbedder):
    def __init__(self, wavelengths, groups: Sequence[Sequence[int]], dim: int = 64, patch: int = 1,
                 spatial_pos: bool = False, T: float = 10000.0, strict_partition: bool = True):
        super().__init__()
        wl = np.asarray(wavelengths, dtype=np.float64)
        C = len(wl)
        validate_groups(groups, C, strict_partition)
        if dim % 2:
            raise ValueError("dim doit être paire")
        self.n_bands, self.n_tokens, self.dim, self.patch = C, len(groups), dim, patch
        self.spatial_pos, self.T = spatial_pos, T
        self.groups = [list(map(int, g)) for g in groups]
        self.group_sizes = [len(g) for g in groups]
        self.proj = nn.ModuleList([nn.Conv2d(len(g), dim, kernel_size=patch, stride=patch) for g in groups])
        for j, g in enumerate(self.groups):
            self.register_buffer(f"idx_{j}", torch.as_tensor(g, dtype=torch.long), persistent=False)
        self._register_pos([wl[g].mean() for g in self.groups])
        if spatial_pos:
            self.dx = (dim * 3 // 8) // 2 * 2
            self.dg = dim - 2 * self.dx
            if self.dx < 2 or self.dg < 2:
                raise ValueError("dim trop petit pour spatial_pos=True")
        else:
            self.dx, self.dg = 0, dim
        self.register_buffer("group_enc", sincos_encoding(torch.arange(len(groups)).float(), self.dg, T),
                             persistent=False)                                   # (G, dg)

    def _encoding(self, h: int, w: int, device, dtype) -> torch.Tensor:
        g = self.group_enc.to(device=device, dtype=dtype)                        # (G, dg)
        if not self.spatial_pos:
            return g                                                             # broadcast sur (B,h,w,G,D)
        G = self.n_tokens
        ex = sincos_encoding(torch.arange(w, device=device).float(), self.dx, self.T).to(dtype)   # (w, dx)
        ey = sincos_encoding(torch.arange(h, device=device).float(), self.dx, self.T).to(dtype)   # (h, dx)
        ex = ex[None, :, None, :].expand(h, w, G, self.dx)
        ey = ey[:, None, None, :].expand(h, w, G, self.dx)
        gg = g[None, None].expand(h, w, G, self.dg)
        return torch.cat([ex, ey, gg], dim=-1)                                   # (h, w, G, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        toks = []
        for j, proj in enumerate(self.proj):
            xg = x.index_select(1, getattr(self, f"idx_{j}"))                   # (B, g_j, H, W)
            toks.append(proj(xg).permute(0, 2, 3, 1))                            # (B, h, w, D)
        t = torch.stack(toks, dim=3)                                             # (B, h, w, G, D)
        return t + self._encoding(t.shape[1], t.shape[2], t.device, t.dtype)
