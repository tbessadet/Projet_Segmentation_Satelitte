"""M4 — Patch embedding dynamique guidé par les longueurs d'onde (DOFA-CLIP, section « Wavelength-aware dynamic encoder »,
repris de DOFA, Xiong et al. 2024a -- cet article n'est PAS dans les fichiers fournis).

Méthode décrite dans DOFA-CLIP :
  1. λ in R^C -> encodage sin-cos 1D : V_λ in R^{C x d_λ} ;
  2. deux couches FC avec connexions résiduelles -> V'_λ ;
  3. concaténation de V'_λ avec des tokens-requêtes appris Q_w (poids) et Q_b (biais) -> Transformer léger ;
  4. deux FC en sortie -> poids M_w et biais M_b d'une convolution de patch (dynamique) ;
  5. patch embedding = conv(x, M_w, M_b) : accepte un nombre ARBITRAIRE de bandes.
NON précisé dans le texte fourni (choix d'implémentation de ce projet, à ne pas attribuer à l'article) :
  * nombre/dimension de Q_w, profondeur et largeur du Transformer, forme exacte des « deux FC résiduelles »
    (ici V' = V + FC2(GELU(FC1(V)))) ;
  * lecture des poids : les sorties des C tokens-longueurs-d'onde -> FC -> (P·P·D) valeurs chacun (donc C·P²·D poids),
    Q_w (P² tokens par défaut) n'agit que via l'attention ; biais = sortie du token Q_b -> FC -> D ;
  * facteur 1/sqrt(C·P²) sur les poids générés (stabilité de variance quand C=310) ;
  * unité de λ : échelle du pipeline (nm/10) passée telle quelle à l'encodage sin-cos (Ω=10000).
ADAPTATION (non publiée) : `groups`. DOFA-CLIP produit UN token par patch (S=1), ce qui rend L-TAE sur l'axe spectral
dégénéré (softmax sur un seul élément). Avec `groups` (partition en groupes de bandes), le MÊME hyper-réseau est appliqué
à chaque groupe avec ses propres longueurs d'onde -> S=G tokens. groups=None reproduit le comportement publié (S=1).
Le pré-entraînement CLIP/VECT/MaKA n'est pas utilisé (sans rapport avec l'embedding spectral lui-même).
Sortie : (B, h, w, S, D), pos = longueur d'onde moyenne de chaque groupe.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .base import SpectralEmbedder, sincos_encoding, validate_groups


class DynamicPatchEmbed(nn.Module):
    """Hyper-réseau : longueurs d'onde (c,) -> (poids (D, c, P, P), biais (D,))."""

    def __init__(self, dim: int, patch: int = 1, d_lambda: int = 128, n_head: int = 4, n_layers: int = 1,
                 n_weight_tokens: Optional[int] = None, T: float = 10000.0):
        super().__init__()
        self.dim, self.patch, self.d_lambda, self.T = dim, patch, d_lambda, T
        nw = n_weight_tokens or patch * patch
        self.fc1 = nn.Linear(d_lambda, d_lambda)
        self.fc2 = nn.Linear(d_lambda, d_lambda)
        self.q_w = nn.Parameter(torch.randn(nw, d_lambda) * 0.02)
        self.q_b = nn.Parameter(torch.randn(1, d_lambda) * 0.02)
        layer = nn.TransformerEncoderLayer(d_lambda, n_head, 2 * d_lambda, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.fc_w = nn.Linear(d_lambda, patch * patch * dim)
        self.fc_b = nn.Linear(d_lambda, dim)

    def forward(self, wavelengths: torch.Tensor):
        c, P, D = wavelengths.numel(), self.patch, self.dim
        v = sincos_encoding(wavelengths, self.d_lambda, self.T)                 # (c, d_lambda)
        v = v + self.fc2(F.gelu(self.fc1(v)))                                   # FC résiduelles
        seq = torch.cat([v, self.q_w, self.q_b], dim=0).unsqueeze(0)            # (1, c+nw+1, d_lambda)
        out = self.transformer(seq)[0]
        w = self.fc_w(out[:c]).view(c, P, P, D).permute(3, 0, 1, 2).contiguous()  # (D, c, P, P)
        w = w / math.sqrt(c * P * P)
        b = self.fc_b(out[-1])                                                  # (D,)
        return w, b


class DOFAEmbedding(SpectralEmbedder):
    def __init__(self, wavelengths, dim: int = 64, patch: int = 1,
                 groups: Optional[Sequence[Sequence[int]]] = None, d_lambda: int = 128, n_head: int = 4,
                 n_layers: int = 1, n_weight_tokens: Optional[int] = None):
        super().__init__()
        wl = torch.as_tensor(np.asarray(wavelengths), dtype=torch.float32)
        C = wl.numel()
        if groups is None:
            groups = [list(range(C))]
        validate_groups(groups, C, strict_partition=False)
        self.n_bands, self.n_tokens, self.dim, self.patch = C, len(groups), dim, patch
        self.groups = [list(map(int, g)) for g in groups]
        self.hyper = DynamicPatchEmbed(dim, patch, d_lambda, n_head, n_layers, n_weight_tokens)
        for j, g in enumerate(self.groups):
            idx = torch.as_tensor(g, dtype=torch.long)
            self.register_buffer(f"idx_{j}", idx, persistent=False)
            self.register_buffer(f"wl_{j}", wl[idx].clone(), persistent=False)
        self._register_pos([float(wl[g].mean()) for g in self.groups])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        toks = []
        for j in range(self.n_tokens):
            xg = x.index_select(1, getattr(self, f"idx_{j}"))                   # (B, g_j, H, W)
            w, b = self.hyper(getattr(self, f"wl_{j}"))
            z = F.conv2d(xg, w.to(xg.dtype), b.to(xg.dtype), stride=self.patch)  # (B, D, h, w)
            toks.append(z.permute(0, 2, 3, 1))
        return torch.stack(toks, dim=3)                                          # (B, h, w, S, D)
