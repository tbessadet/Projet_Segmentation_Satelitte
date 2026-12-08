"""Partie COMMUNE à tous les embeddings : mêmes couches aval pour comparer les embeddings à architecture égale.

SpectralBackbone  : embedder -> TransformerEncoder (mix) -> pooling LTAE sur l'axe spectral -> (B, D, h, w).
                    Reprend à l'identique `SpectralEncoder.mix` / `.pool` de modeles/train_semseg.py
                    (le LTAE est importé de ce fichier, pas recopié).
EmbeddingSemSeg   : SpectralBackbone + Unet(resnet18) de smp : même interface que `SemSeg` du camarade
                    (entrée (B,C,H,W) standardisée, sortie (B,K,H,W)) -> utilisable tel quel avec `fit` / `evaluate`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from modeles.train_semseg import LTAE

from .base import SpectralEmbedder


class SpectralBackbone(nn.Module):
    def __init__(self, embedder: SpectralEmbedder, n_layers: int = 1, n_head: int = 8, dropout: float = 0.1):
        super().__init__()
        d = embedder.dim
        self.embedder = embedder
        layer = nn.TransformerEncoderLayer(d, n_head, 2 * d, dropout, batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.pool = LTAE(n=d, n_head=n_head, d_k=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.embedder(x)                                   # (B, h, w, S, D)
        B, h, w, S, D = t.shape
        seq = self.mix(t.reshape(B * h * w, S, D))             # (BHW, S, D)
        z = self.pool(seq, self.embedder.pos)                  # (BHW, D)
        return z.view(B, h, w, D).permute(0, 3, 1, 2)          # (B, D, h, w)


class EmbeddingSemSeg(nn.Module):
    def __init__(self, embedder: SpectralEmbedder, n_classes: int = 32, unet_encoder: str = "resnet18", **backbone_kw):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.spec = SpectralBackbone(embedder, **backbone_kw)
        self.spat = smp.Unet(unet_encoder, encoder_weights=None, in_channels=embedder.dim, classes=n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.spec(x)
        if z.shape[-2:] != x.shape[-2:]:                       # patch > 1 : retour à la résolution pixel
            z = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.spat(z)
