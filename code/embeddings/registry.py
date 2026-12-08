"""Fabrique unique : construit chaque embedder avec ses réglages par défaut (modifiables via **kw)."""
from __future__ import annotations

import numpy as np

from .base import DEFAULT_EDGES_UM, groups_from_wavelength_edges
from .current_tokenizer import CurrentTokenizer
from .dofa_dynamic import DOFAEmbedding
from .pca_embedding import PCAEmbedder
from .satmae_group import SatMAEGroupEmbedding
from .spectralgpt_tokens import SpectralGPTEmbedding

NAMES = ("current", "pca", "satmae_group", "spectralgpt", "dofa")


def build_embedder(name: str, wavelengths, dim: int = 64, fit_loader=None, mean=None, std=None,
                   device="cpu", **kw):
    """wavelengths : échelle du pipeline (nm/10), longueur C=310.
    fit_loader/mean/std : uniquement pour 'pca' (ajusté sur le TRAIN) ; si fit_loader=None, la PCA n'est pas ajustée."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    if name == "current":
        return CurrentTokenizer(wl, dim=dim, **{"k": 10, **kw})
    if name == "pca":
        e = PCAEmbedder(wl, dim=dim, **{"n_components": 30, **kw})
        return e.fit_from_loader(fit_loader, mean, std, device) if fit_loader is not None else e
    if name == "satmae_group":
        edges = kw.pop("edges_um", DEFAULT_EDGES_UM)
        return SatMAEGroupEmbedding(wl, groups_from_wavelength_edges(wl, edges), dim=dim, **kw)
    if name == "spectralgpt":
        return SpectralGPTEmbedding(wl, dim=dim, **{"p": 1, "k": 10, **kw})
    if name == "dofa":
        edges = kw.pop("edges_um", DEFAULT_EDGES_UM)
        grouped = kw.pop("grouped", True)
        groups = groups_from_wavelength_edges(wl, edges) if grouped else None
        return DOFAEmbedding(wl, dim=dim, groups=groups, **kw)
    raise ValueError(f"embedder inconnu : {name}. Choix : {NAMES}")
