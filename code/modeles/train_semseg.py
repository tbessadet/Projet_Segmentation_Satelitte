"""Entraînement / validation / test pour la segmentation sémantique hyperspectrale.

Hypothèses :
  - les DataLoaders renvoient x : (B, H, W, C) float et y : (B, H, W) entier ;
  - les pixels non annotés (et les pixels mixtes) valent IGNORE dans y ;
  - le découpage train/val/test est déjà fait (par zones spatiales).
Si tes labels vont de 1 à 32 avec 0 = non annoté, décale-les (y-1, 0 -> IGNORE) dans le Dataset.
"""
import copy
import math
import time

import torch
import torch.nn.functional as F
from torch import nn

IGNORE = 255
LABEL_OFFSET = 1   # 1 si 0 = "non annoté" et classes 1..32 ; 0 si 0 est une vraie classe


def prep_x(x):
    """(B, H, W, C) -> (B, C, H, W)."""
    return x.permute(0, 3, 1, 2).contiguous()


def prep_y(y):
    """Décale les labels (0 -> -1 -> IGNORE) pour obtenir des classes 0..K-1."""
    y = y.long() - LABEL_OFFSET
    y[y < 0] = IGNORE
    return y


class SpectralEncoder(nn.Module):
    """(B,C,H,W) -> (B,d,H,W) : jetons = groupes de k bandes voisines."""
    def __init__(self, wavelengths, d=64, k=10, n_layers=1, n_head=8, dropout=0.1):
        super().__init__()
        wl = torch.tensor(wavelengths, dtype=torch.float32)
        # longueur d'onde centrale de chaque jeton
        self.register_buffer('wl_tok', F.avg_pool1d(wl[None, None], k, k)[0, 0])  # (S,)
        self.tok = nn.Conv1d(1, d, kernel_size=k, stride=k)   # (N,1,C) -> (N,d,S)
        self.norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, n_head, 2 * d, dropout,
                                           batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, n_layers)      # interactions entre bandes
        self.pool = LTAE(n=d, n_head=n_head, d_k=8)            # ton LTAE, inchangé
        self.d = d

    def forward(self, x):
        B, C, H, W = x.shape
        s = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
        t = self.tok(s).transpose(1, 2)                        # (BHW, S, d)
        t = self.norm(t) + self.pool.pos_enc(self.wl_tok)      # (S,d) en broadcast
        t = self.mix(t)
        z = self.pool(t, self.wl_tok)                          # (BHW, d)
        return z.view(B, H, W, self.d).permute(0, 3, 1, 2)     # (B,d,H,W)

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
    
class SemSeg(nn.Module):
    def __init__(self, wavelengths, d=64, n_classes=32):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.spec = SpectralEncoder(wavelengths, d)
        self.spat = smp.Unet("resnet18", encoder_weights=None,
                             in_channels=d, classes=n_classes)
    def forward(self, x):
        return self.spat(self.spec(x))                         # (B,K,H,W)


# ---------- statistiques d'entrée ----------
@torch.no_grad()
def band_stats(loader, C, max_batches=None):
    """Moyenne et écart-type par bande, calculés sur le train uniquement."""
    s = torch.zeros(C, dtype=torch.float64)
    s2 = torch.zeros(C, dtype=torch.float64)
    n = 0
    for i, (x, _) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x = prep_x(x).double()
        s += x.sum((0, 2, 3))
        s2 += (x ** 2).sum((0, 2, 3))
        n += x.numel() // C
    mean = s / n
    std = (s2 / n - mean ** 2).sqrt().clamp_min(1e-6)
    return mean.float(), std.float()


@torch.no_grad()
def class_counts(loader, K):
    c = torch.zeros(K, dtype=torch.long)
    for _, y in loader:
        y = prep_y(y)
        y = y[y != IGNORE]
        c += torch.bincount(y.flatten().long(), minlength=K)
    return c


# ---------- métriques ----------
def update_conf(conf, logits, y, K):
    pred = logits.argmax(1)
    m = y != IGNORE
    idx = y[m] * K + pred[m]
    conf += torch.bincount(idx, minlength=K * K).view(K, K)


def metrics_from_conf(conf):
    conf = conf.double()
    tp = conf.diag()
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    iou = tp / (tp + fp + fn)
    present = conf.sum(1) > 0                    # classes présentes dans la vérité terrain
    return {
        "oa": (tp.sum() / conf.sum()).item(),
        "miou": iou[present].mean().item(),
        "iou": iou.cpu(),
    }


# ---------- une époque ----------
def run_epoch(model, loader, crit, K, device, mean, std, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    conf = torch.zeros(K, K, dtype=torch.long, device=device)
    tot_loss, n_batches = 0.0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = (prep_x(x).to(device, non_blocking=True) - mean) / std
            y = prep_y(y).to(device, non_blocking=True)
            if not (y != IGNORE).any():          # CE donnerait NaN si tout est ignoré
                continue
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = model(x)                # (B, K, H, W)
            loss = crit(logits.float(), y)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
            update_conf(conf, logits.detach(), y, K)
            tot_loss += loss.item()
            n_batches += 1
    out = metrics_from_conf(conf)
    out["loss"] = tot_loss / max(n_batches, 1)
    return out


# ---------- boucle complète ----------
def fit(model, train_loader, val_loader, K=32, C=310, epochs=50, lr=1e-3,
        weight_decay=1e-2, patience=10, class_weighting=True,
        ckpt_path="best_semseg.pt", log_fn=None, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    mean, std = band_stats(train_loader, C)
    mean, std = mean.view(1, C, 1, 1).to(device), std.view(1, C, 1, 1).to(device)

    weight = None
    if class_weighting:                           # inverse de la racine de la fréquence
        c = class_counts(train_loader, K).float()
        w = (c.sum() / (K * c.clamp_min(1))).sqrt()
        w[c == 0] = 0
        weight = (w / w[c > 0].mean()).to(device)
    crit = nn.CrossEntropyLoss(weight=weight, ignore_index=IGNORE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.1)

    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, crit, K, device, mean, std, opt, sched)
        va = run_epoch(model, val_loader, crit, K, device, mean, std)
        print(f"ep {ep:03d} | train loss {tr['loss']:.4f} mIoU {tr['miou']:.3f} "
              f"| val loss {va['loss']:.4f} OA {va['oa']:.3f} mIoU {va['miou']:.3f} "
              f"| {time.time() - t0:.0f}s")
        if log_fn:                                # ex. log_fn=mlflow.log_metrics
            log_fn({"train_loss": tr["loss"], "train_miou": tr["miou"],
                    "val_loss": va["loss"], "val_oa": va["oa"],
                    "val_miou": va["miou"]}, step=ep)
        if va["miou"] > best:                     # critère : mIoU val (pas la loss)
            best, bad = va["miou"], 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model": best_state, "mean": mean.cpu(), "std": std.cpu()},
                       ckpt_path)
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    return model, mean, std, crit


@torch.no_grad()
def evaluate(model, loader, crit, K, mean, std, device=None):
    device = device or next(model.parameters()).device
    res = run_epoch(model, loader, crit, K, device, mean, std)
    print(f"TEST | OA {res['oa']:.3f}  mIoU {res['miou']:.3f}")
    print("IoU par classe :", [round(v, 3) for v in res["iou"].tolist()])
    return res


# ---------- exemple d'utilisation ----------
# model = SemSeg(wavelengths, d=64, n_classes=32)
# model, mean, std, crit = fit(model, train_loader, val_loader, K=32, C=310,
#                              epochs=50, lr=1e-3)
# evaluate(model, test_loader, crit, 32, mean, std)
#
# DataLoader conseillé : batch_size=4..8, shuffle=True (train), num_workers>0, pin_memory=True.
# Test de santé avant un vrai run : surapprendre 1 seul batch (la loss doit tendre vers ~0).