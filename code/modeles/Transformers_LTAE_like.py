import math
from turtle import pos

import torch
import torch.nn.functional as F
from torch import nn


class BandEncoder(nn.Module):
    """(B,C,H,W) -> (B,C,n,h,w) ; CNN partagé entre les bandes."""
    def __init__(self, n=128, n_in=False):
        super().__init__()
        def block(dim_in, dim_out):
            return nn.Sequential(nn.Conv2d(dim_in, dim_out, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(dim_out), nn.ReLU(inplace=True))
        self.net = nn.Sequential(                                # (B*C, 1, 64, 64)
            block(1, 32), nn.MaxPool2d(2),                       # (B*C, 32, 32, 32)
            block(32, 64), nn.MaxPool2d(2),                      # (B*C, 64, 16, 16)
            block(64, n))                                        # (B*C, 64, 16, 16) -> (B*C, n, 16, 16)

    def forward(self, x):
        B, C, H, W = x.shape                    # (B, C, H, W)
        z = self.net(x.reshape(B * C, 1, H, W)) # (B*C, 1, H, W)
        return z.view(B, C, *z.shape[1:])                 # (B, C, n, h, w)

class CanalEncoder(nn.Module):
    """(B,C,H,W) -> (B,C,n,h,w) ; un CNN indépendant par bande (convolutions groupées)."""
    def __init__(self, n=128, C=3):
        super().__init__()
        self.C = C

        def block(dim_in, dim_out):
            return nn.Sequential(
                nn.Conv2d(C * dim_in, C * dim_out, 3, padding=1, groups=C, bias=False),
                nn.BatchNorm2d(C * dim_out), nn.ReLU(inplace=True))
        self.net = nn.Sequential(                                    # (B, 1, 64, 64)
                block(1, 32), nn.MaxPool2d(2),                       # (B, 32, 32, 32)
                block(32, 64), nn.MaxPool2d(2),                      # (B, 64, 16, 16)
                block(64, n))                                        # (B, C*n, 16, 16)
        
    def forward(self, x):   # (B, C, H, W)
        z = self.net(x)     # (B, C*n, h, w)
        return z.view(x.size(0), self.C, -1, *z.shape[2:])           # (B, C, n, h, w)

class LTAE(nn.Module):
    """(B,S,n) + positions (B,S) -> (B,n)"""
    def __init__(self, n=128, n_head=16, d_k=8, dropout=0.2, T=1000):
        super().__init__()
        assert n % n_head == 0
        self.n, self.h, self.d_k, self.T = n, n_head, d_k, T
        self.norm_in = nn.LayerNorm(n)
        self.Q = nn.Parameter(torch.randn(n_head, d_k) * math.sqrt(2.0 / d_k))
        self.fc_k = nn.Linear(n, n_head * d_k)
        self.drop = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(n)

    def pos_enc(self, pos):     # Encode la position dans le spectre
        i = torch.arange(self.n, device=pos.device)
        div = torch.pow(self.T, 2 * (i // 2) / self.n)
        pe = pos[..., None] / div
        pe = torch.stack([torch.sin(pe[..., 0::2]), torch.cos(pe[..., 1::2])], -1)
        return pe.flatten(-2)                               # (B,S,n)

    def forward(self, x, pos):
        B, S, _ = x.shape
        x = self.norm_in(x) + self.pos_enc(pos)
        k = self.fc_k(x).view(B, S, self.h, self.d_k)
        attn = torch.einsum('hd,bshd->bhs', self.Q, k) / math.sqrt(self.d_k)
        attn = self.drop(attn.softmax(-1))              # softmax sur les bandes
        v = x.view(B, S, self.h, self.n // self.h)      # valeurs = chunks de x
        out = torch.einsum('bhs,bshc->bhc', attn, v).reshape(B, self.n)
        return self.norm_out(out)

class SpectralLTAE(nn.Module):
    def __init__(self, wavelengths, encoder="band", n=128, n_classes=10, dropout=0.3):
        """wavelengths : positions des bandes (même échelle que pos_enc, ex. nm/10)."""
        super().__init__()
        E = {"band": BandEncoder, "canal": CanalEncoder}
        C = len(wavelengths) 
        self.enc = E[encoder](n, C)
        self.ltae = LTAE(n)
        self.head = nn.Sequential(
            nn.Linear(n, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, n_classes))
        self.register_buffer('pos', torch.tensor(wavelengths, dtype=torch.float32))

    def forward(self, x, return_attn=False):                # x : (B, C, H, W)
        B, _, H, W = x.shape
        f = self.enc(x)                                     # (B, C, n, h, w)   
        _, C, n, h, w = f.shape
        f = f.permute(0, 3, 4, 1, 2).reshape(B*h*w, C, n)   # une séquence par pixel                         
        pos = self.pos.expand(B * h * w, -1)
        z = self.head(self.ltae(f, pos))                    # (B*h*w, K)
        z = z.view(B, h, w, -1).permute(0, 3, 1, 2)         # (B, K, h, w)
        return F.interpolate(z, size=(H, W), mode='bilinear', align_corners=False)  # (B, K, H, W)