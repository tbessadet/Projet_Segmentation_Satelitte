"""Briques communes aux embeddings spectraux.

Contrat commun (voir SpectralEmbedder) :
    entrée  x      : (B, C, H, W)  float, déjà standardisé par bande (comme dans `fit` de train_semseg)
    sortie  tokens : (B, h, w, S, D)
        h = H // patch, w = W // patch   (patch = 1 -> résolution pixel conservée)
        S = nombre de jetons spectraux (l'axe "temporel" d'un L-TAE : l'attention porte sur S)
        D = dimension d'un jeton
    attribut `pos` : (S,) position de chaque jeton, à l'échelle du pipeline (nm/10 = µm * 100),
                     utilisable directement par LTAE.pos_enc.

Échelle des longueurs d'onde : le notebook utilise `dataset.wv_[dataset.bbl_] * 100` (µm -> nm/10).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
from torch import nn

PIPELINE_WL_SCALE = 100.0                    # µm -> échelle du pipeline (nm/10)
DEFAULT_EDGES_UM = (0.7, 1.0, 1.3, 1.8)      # CHOIX DU PROJET (pas d'un article) : VIS | 0.7-1.0 | 1.0-1.3 | 1.3-1.8 | >=1.8 µm


def sincos_encoding(pos, dim: int, T: float = 1000.0) -> torch.Tensor:
    """Encodage sinus/cosinus 1D, identique à `LTAE.pos_enc` (T=1000) du code du camarade.

    pos : tenseur (...,) de positions (ici des longueurs d'onde à l'échelle du pipeline)
    dim : dimension de l'encodage (paire)
    T   : constante de fréquence (SatMAE Éq. 1 : Ω=10000 ; LTAE du projet : 1000)
    Retour : (..., dim), sin/cos entrelacés [sin(e0), cos(o0), sin(e1), cos(o1), ...].
    """
    if dim % 2 != 0:
        raise ValueError(f"dim doit être paire, reçu {dim}")
    pos = torch.as_tensor(pos).float()
    i = torch.arange(dim, device=pos.device)
    div = T ** (2 * (i // 2).float() / dim)
    pe = pos[..., None] / div
    pe = torch.stack([torch.sin(pe[..., 0::2]), torch.cos(pe[..., 1::2])], dim=-1)
    return pe.flatten(-2)


def groups_from_wavelength_edges(wavelengths: Sequence[float], edges_um: Sequence[float] = DEFAULT_EDGES_UM,
                                 scale: float = PIPELINE_WL_SCALE) -> List[List[int]]:
    """Partition des bandes en groupes de longueurs d'onde voisines (indices 0-based dans les 310 bandes valides).
    `wavelengths` est à l'échelle du pipeline ; `edges_um` en µm. Les groupes vides sont supprimés."""
    wl_um = np.asarray(wavelengths, dtype=np.float64) / scale
    gid = np.digitize(wl_um, np.asarray(edges_um, dtype=np.float64))
    groups = [np.where(gid == g)[0].tolist() for g in range(len(edges_um) + 1)]
    return [g for g in groups if len(g) > 0]


def contiguous_groups(n_bands: int, n_groups: int) -> List[List[int]]:
    """G groupes contigus de tailles (quasi) égales."""
    return [a.tolist() for a in np.array_split(np.arange(n_bands), n_groups)]


def validate_groups(groups: Sequence[Sequence[int]], n_bands: int, strict_partition: bool = True) -> None:
    seen: List[int] = []
    for g in groups:
        if len(g) == 0:
            raise ValueError("groupe vide")
        if min(g) < 0 or max(g) >= n_bands:
            raise ValueError(f"indice de bande hors [0, {n_bands - 1}]")
        seen.extend(int(i) for i in g)
    if strict_partition and sorted(seen) != list(range(n_bands)):
        raise ValueError("les groupes ne forment pas une partition des bandes "
                         "(strict_partition=False pour autoriser des bandes écartées / doublons)")


class SpectralEmbedder(nn.Module):
    """Classe de base : voir le contrat dans la docstring du module.

    Les sous-classes doivent définir : n_bands (C), n_tokens (S), dim (D), patch (P) et appeler
    `self._register_pos(pos)` avec un tenseur de taille S.
    """
    n_bands: int
    n_tokens: int
    dim: int
    patch: int = 1

    def _register_pos(self, pos) -> None:
        self.register_buffer("pos", torch.as_tensor(pos, dtype=torch.float32).clone().reshape(-1))

    def check_input(self, x: torch.Tensor) -> None:
        if x.dim() != 4 or x.shape[1] != self.n_bands:
            raise ValueError(f"entrée attendue (B, {self.n_bands}, H, W), reçu {tuple(x.shape)}")
        if self.patch > 1 and (x.shape[2] % self.patch or x.shape[3] % self.patch):
            raise ValueError(f"H et W doivent être multiples de patch={self.patch}, reçu {tuple(x.shape[2:])}")

    def output_shape(self, H: int, W: int):
        return (H // self.patch, W // self.patch, self.n_tokens, self.dim)

    def describe(self) -> dict:
        return {"classe": type(self).__name__, "C": self.n_bands, "S": self.n_tokens, "D": self.dim,
                "patch": self.patch, "params": sum(p.numel() for p in self.parameters())}

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


def tokens_to_sequences(t: torch.Tensor) -> torch.Tensor:
    """(B,h,w,S,D) -> (B*h*w, S, D) : une séquence spectrale par pixel (format d'entrée de LTAE / L-TAE)."""
    B, h, w, S, D = t.shape
    return t.reshape(B * h * w, S, D)
