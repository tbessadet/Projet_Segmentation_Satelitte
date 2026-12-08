"""M1 — Embedding PCA (réduction de dimension spectrale de SEEDS-1D CNN, Sec. II / III).

Article : PCA conservant 15 composantes (SV, UP) ou 30 (IP). Ici : 30 par défaut (réglable).
NON publié / ADAPTATIONS (à distinguer de l'article) :
  * Pour obtenir une séquence exploitable par L-TAE, chaque composante j devient un jeton
        token_j = score_j * w_j + b_j        (w_j, b_j in R^D appris, un couple par composante)
    La PCA elle-même (composantes, moyenne) est GELÉE : seule la levée vers D est apprise.
  * Position des jetons = indice de la composante (les CP n'ont pas de longueur d'onde).
  * Ajustement sur le TRAIN uniquement (l'article ajuste la PCA sur l'image entière : fuite possible).
  * Les pixels sans donnée (spectre entièrement nul) sont exclus de l'ajustement.
  * `whiten` (division par l'écart-type de chaque CP) : option du projet, absente de l'article (False par défaut).

Utilisation :
    mean, std = band_stats(train_loader, C)              # mêmes stats que `fit` (train uniquement)
    emb = PCAEmbedder(wavelengths, 30, dim=64).fit_from_loader(train_loader, mean, std)
Le modèle reçoit x déjà standardisé ; la PCA est donc ajustée sur les spectres standardisés.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .base import SpectralEmbedder


class PCAEmbedder(SpectralEmbedder):
    def __init__(self, wavelengths, n_components: int = 30, dim: int = 64, whiten: bool = False):
        super().__init__()
        C = len(wavelengths)
        if not 1 <= n_components <= C:
            raise ValueError(f"n_components doit être dans [1, {C}]")
        self.n_bands, self.n_tokens, self.dim, self.patch, self.whiten = C, n_components, dim, 1, whiten
        self.register_buffer("mean", torch.zeros(C))
        self.register_buffer("components", torch.zeros(n_components, C))
        self.register_buffer("explained_variance", torch.zeros(n_components))
        self.register_buffer("total_variance", torch.zeros(()))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self._register_pos(torch.arange(n_components, dtype=torch.float32))
        self.lift_w = nn.Parameter(torch.randn(n_components, dim))
        self.lift_b = nn.Parameter(torch.zeros(n_components, dim))

    # ---------- ajustement ----------
    @torch.no_grad()
    def _set_from_moments(self, n: int, s1: torch.Tensor, s2: torch.Tensor) -> "PCAEmbedder":
        mean = s1 / n
        cov = (s2 - n * torch.outer(mean, mean)) / max(n - 1, 1)
        evals, evecs = torch.linalg.eigh(cov)               # ordre croissant
        evals, evecs = evals.flip(0).clamp_min(0), evecs.flip(1)
        k = self.n_tokens
        comps = evecs[:, :k].T.clone()                      # (k, C)
        idx = comps.abs().argmax(dim=1)
        signs = torch.sign(comps[torch.arange(k), idx])
        signs[signs == 0] = 1.0                             # signe déterministe : plus grand coefficient > 0
        comps = comps * signs[:, None]
        self.mean.copy_(mean.float())
        self.components.copy_(comps.float())
        self.explained_variance.copy_(evals[:k].float())
        self.total_variance.copy_(torch.trace(cov).float())
        self.fitted.fill_(True)
        return self

    @torch.no_grad()
    def fit_from_pixels(self, X: torch.Tensor) -> "PCAEmbedder":
        """X : (N, C) spectres (déjà standardisés comme l'entrée du modèle)."""
        X = X.detach().to("cpu", torch.float64)
        if X.shape[1] != self.n_bands or X.shape[0] < 2:
            raise ValueError(f"X doit être (N>=2, {self.n_bands}), reçu {tuple(X.shape)}")
        return self._set_from_moments(X.shape[0], X.sum(0), X.T @ X)

    @torch.no_grad()
    def fit_from_loader(self, loader, mean=None, std=None, device="cpu", max_batches=None,
                        drop_nodata: bool = True) -> "PCAEmbedder":
        """Ajustement en flux sur un DataLoader TRAIN : batches (x, y), x : (B, H, W, C) (canaux en dernier).
        mean/std : (C,) ou (1,C,1,1) -- mêmes statistiques que `fit` (band_stats(train_loader, C))."""
        C = self.n_bands
        if mean is not None:
            mean = torch.as_tensor(mean).reshape(-1).to(device, torch.float64)
            std = torch.as_tensor(std).reshape(-1).to(device, torch.float64)
        n, s1, s2 = 0, torch.zeros(C, dtype=torch.float64, device=device), torch.zeros(C, C, dtype=torch.float64, device=device)
        for i, (x, _) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x = x.reshape(-1, x.shape[-1]).to(device, torch.float64)
            if x.shape[1] != C:
                raise ValueError(f"x doit avoir {C} bandes en dernière dimension")
            if drop_nodata:
                x = x[(x != 0).any(dim=1)]                  # test sur les valeurs brutes, avant standardisation
            if mean is not None:
                x = (x - mean) / std
            n += x.shape[0]
            s1 += x.sum(0)
            s2 += x.T @ x
        if n < 2:
            raise ValueError("aucun pixel valide pour ajuster la PCA")
        return self._set_from_moments(n, s1.cpu(), s2.cpu())

    @property
    def explained_variance_ratio(self) -> torch.Tensor:
        return self.explained_variance / self.total_variance.clamp_min(1e-12)

    # ---------- forward ----------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        if not bool(self.fitted):
            raise RuntimeError("PCAEmbedder non ajusté : appeler fit_from_loader(...) ou fit_from_pixels(...)")
        dt = x.dtype
        xc = x.permute(0, 2, 3, 1) - self.mean.to(dt)                    # (B,H,W,C)
        scores = xc @ self.components.t().to(dt)                         # (B,H,W,k)
        if self.whiten:
            scores = scores / self.explained_variance.clamp_min(1e-12).sqrt().to(dt)
        return scores.unsqueeze(-1) * self.lift_w.to(dt) + self.lift_b.to(dt)   # (B,H,W,k,D)
