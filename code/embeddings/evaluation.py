"""Évaluation des embeddings (section « évaluation » du cahier des charges).

Deux familles de métriques, à ne pas confondre :
  A. QUALITÉ DE REPRÉSENTATION (directe, sans la tête de segmentation) :
       profile_embedder      : paramètres, forme de sortie, taille mémoire de la sortie, temps/batch, pic mémoire GPU
       noise_sensitivity     : stabilité = variation relative de l'embedding sous bruit gaussien d'entrée
       linear_cka            : similarité de deux représentations (ex. deux graines -> stabilité inter-graines)
       linear_probe          : sonde linéaire (train -> val), OA et F1 macro
       silhouette            : séparabilité des classes (échantillon de pixels validation)
       project_2d / plot     : PCA / t-SNE / UMAP (UMAP si `umap-learn` est installé)
  B. PERFORMANCE DE TÂCHE : classifieur du camarade (EmbeddingSemSeg + fit/evaluate) -> voir run_comparison.py.

ATTENTION : un embedder à poids aléatoires (non entraîné) n'a pas de sens pour A, sauf PCA (ajustée). Évaluer un embedder
APRÈS entraînement (supervisé avec EmbeddingSemSeg, ou auto-supervisé plus tard). Si l'embedder a été entraîné avec les
labels du train, la sonde linéaire mesure la transférabilité sur la VALIDATION, pas une qualité non supervisée.
Anti-fuite : la sonde est ajustée sur les pixels du train uniquement (standardisation des features comprise) ;
les métriques sont calculées sur la validation.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn


# ---------- A1. coût ----------
@torch.no_grad()
def profile_embedder(embedder: nn.Module, x: torch.Tensor, n_warmup: int = 1, n_iter: int = 3) -> Dict:
    """x : (B, C, H, W) standardisé, sur le device voulu (l'embedder doit y être)."""
    embedder.eval()
    dev = x.device
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    for _ in range(n_warmup):
        out = embedder(x)
    sync()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        out = embedder(x)
    sync()
    dt = (time.perf_counter() - t0) / n_iter
    return {
        "params": sum(p.numel() for p in embedder.parameters()),
        "params_trainable": sum(p.numel() for p in embedder.parameters() if p.requires_grad),
        "out_shape": tuple(out.shape),                       # (B,h,w,S,D)
        "out_MB": out.numel() * out.element_size() / 2 ** 20,
        "ms_per_batch": dt * 1000,
        "peak_gpu_MB": torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None,
    }


# ---------- A2. stabilité ----------
@torch.no_grad()
def noise_sensitivity(embedder: nn.Module, x: torch.Tensor, sigma: float = 0.05, seed: int = 0) -> float:
    """||f(x + sigma*eps) - f(x)|| / ||f(x)||, eps ~ N(0,1) (x standardisé : sigma en écarts-types de bande)."""
    embedder.eval()
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(x.shape, generator=g).to(x.device, x.dtype)
    a, b = embedder(x), embedder(x + sigma * eps)
    return float((b - a).norm() / a.norm().clamp_min(1e-12))


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """CKA linéaire (Kornblith et al. 2019 -- référence standard, absente des articles fournis) entre X (N,d1) et Y (N,d2),
    mêmes N échantillons. 1 = identiques à une transformation orthogonale/échelle près."""
    X, Y = X.double(), Y.double()
    X, Y = X - X.mean(0, keepdim=True), Y - Y.mean(0, keepdim=True)
    num = ((X.T @ Y) ** 2).sum()
    den = torch.linalg.norm(X.T @ X) * torch.linalg.norm(Y.T @ Y)
    return float(num / den.clamp_min(1e-30))


# ---------- extraction de features par pixel ----------
@torch.no_grad()
def extract_pixel_features(embedder: nn.Module, loader, mean, std, device, reduce: str = "flatten",
                           max_pixels: int = 20000, n_classes: int = 32, seed: int = 0):
    """Features des pixels ANNOTÉS (labels 1..n_classes ; 0 et 40 exclus), tirés au hasard.
    loader : batches (x (B,H,W,C), y (B,H,W)) comme dans le notebook ; mean/std : (C,) ou (1,C,1,1).
    reduce : 'flatten' -> (S*D) ; 'mean' -> (D) (moyenne sur l'axe spectral : perd la structure spectrale).
    Retour : X (N, F) float32 CPU, y (N,) classes 0..n_classes-1."""
    if reduce not in ("flatten", "mean"):
        raise ValueError("reduce in {'flatten','mean'}")
    embedder.eval()
    mean = torch.as_tensor(mean).reshape(1, -1, 1, 1).to(device)
    std = torch.as_tensor(std).reshape(1, -1, 1, 1).to(device)
    rng = torch.Generator().manual_seed(seed)
    cap = max(1, math.ceil(max_pixels / max(1, len(loader))))
    feats, labels = [], []
    for x, y in loader:
        x = (x.to(device).permute(0, 3, 1, 2).float() - mean) / std
        y = y.to(device).long()
        H, W = y.shape[1:]
        bi, ii, jj = ((y >= 1) & (y <= n_classes)).nonzero(as_tuple=True)
        if bi.numel() == 0:
            continue
        if bi.numel() > cap:
            sel = torch.randperm(bi.numel(), generator=rng)[:cap].to(device)
            bi, ii, jj = bi[sel], ii[sel], jj[sel]
        t = embedder(x)                                             # (B,h,w,S,D)
        h, w = t.shape[1:3]
        f = t[bi, (ii * h) // H, (jj * w) // W]                     # (n, S, D)
        f = f.reshape(f.shape[0], -1) if reduce == "flatten" else f.mean(1)
        feats.append(f.float().cpu())
        labels.append((y[bi, ii, jj] - 1).cpu())
    if not feats:
        raise ValueError("aucun pixel annoté dans le loader")
    X, Y = torch.cat(feats), torch.cat(labels)
    return X[:max_pixels], Y[:max_pixels]


# ---------- A3. séparabilité ----------
def linear_probe(Xtr, ytr, Xva, yva, n_classes: int = 32, epochs: int = 200, lr: float = 1e-2,
                 weight_decay: float = 1e-4, seed: int = 0, device: str = "cpu") -> Dict:
    """Régression logistique (plein batch, Adam). Standardisation estimée sur Xtr uniquement."""
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp_min(1e-6)
    Xtr_n, Xva_n = ((Xtr - mu) / sd).to(device), ((Xva - mu) / sd).to(device)
    lin = nn.Linear(Xtr.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=weight_decay)
    ytr_d = ytr.to(device)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(lin(Xtr_n), ytr_d).backward()
        opt.step()
    with torch.no_grad():
        pred = lin(Xva_n).argmax(1).cpu()
    from sklearn.metrics import f1_score
    present = sorted(set(yva.tolist()))
    return {"probe_oa": float((pred == yva).float().mean()),
            "probe_f1_macro": float(f1_score(yva.numpy(), pred.numpy(), labels=present, average="macro",
                                             zero_division=0))}


def silhouette(X, y, sample: int = 5000, seed: int = 0) -> float:
    try:
        from sklearn.metrics import silhouette_score
        if len(set(y.tolist())) < 2:
            return float("nan")
        return float(silhouette_score(X.numpy(), y.numpy(), sample_size=min(sample, len(y) - 1), random_state=seed))
    except Exception:
        return float("nan")


def project_2d(X, method: str = "pca", seed: int = 0):
    """Projection 2D de X (N,F) -> (N,2). method : 'pca' | 'tsne' | 'umap'."""
    Xn = X.numpy() if hasattr(X, "numpy") else X
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(2, random_state=seed).fit_transform(Xn)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(2, init="pca", perplexity=min(30, max(2, len(Xn) // 4)), random_state=seed).fit_transform(Xn)
    if method == "umap":
        import umap  # pip install umap-learn
        return umap.UMAP(n_components=2, random_state=seed).fit_transform(Xn)
    raise ValueError(method)


def plot_projection(Z, y, title: str = "", path: Optional[str] = None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y.numpy() if hasattr(y, "numpy") else y, s=3, cmap="tab20")
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, label="classe")
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


# ---------- orchestration ----------
def evaluate_embedder_intrinsic(embedder, train_loader, val_loader, mean, std, device, n_classes: int = 32,
                                reduce: str = "flatten", max_pixels: int = 20000, seed: int = 0) -> Dict:
    """Métriques de la famille A pour un embedder déjà entraîné (voir l'avertissement en tête de module)."""
    embedder = embedder.to(device).eval()
    m = torch.as_tensor(mean).reshape(1, -1, 1, 1).to(device)
    s = torch.as_tensor(std).reshape(1, -1, 1, 1).to(device)
    xb = next(iter(val_loader))[0]
    x = (xb.to(device).permute(0, 3, 1, 2).float() - m) / s
    res = profile_embedder(embedder, x)
    res["noise_sensitivity"] = noise_sensitivity(embedder, x)
    Xtr, ytr = extract_pixel_features(embedder, train_loader, mean, std, device, reduce, max_pixels, n_classes, seed)
    Xva, yva = extract_pixel_features(embedder, val_loader, mean, std, device, reduce, max_pixels, n_classes, seed)
    res.update(linear_probe(Xtr, ytr, Xva, yva, n_classes, seed=seed))
    res["silhouette_val"] = silhouette(Xva, yva, seed=seed)
    res["feature_dim"] = Xtr.shape[1]
    return res


class ResultsTable:
    """Regroupe les résultats de toutes les méthodes/graines ; export CSV et tableau markdown (moyenne ± écart-type)."""

    def __init__(self):
        self.rows: List[Dict] = []

    def add(self, method: str, seed: int, **metrics) -> None:
        self.rows.append({"method": method, "seed": seed, **metrics})

    def to_csv(self, path: str) -> None:
        import csv
        keys = sorted({k for r in self.rows for k in r}, key=lambda k: (k not in ("method", "seed"), k))
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(self.rows)

    def to_markdown(self) -> str:
        methods = list(dict.fromkeys(r["method"] for r in self.rows))
        keys = [k for k in dict.fromkeys(k for r in self.rows for k in r)
                if k not in ("method", "seed") and all(isinstance(r.get(k), (int, float)) or k not in r
                                                         for r in self.rows)]
        lines = ["| method | n_seeds | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 2)]
        for m in methods:
            rs = [r for r in self.rows if r["method"] == m]
            cells = []
            for k in keys:
                v = torch.tensor([float(r[k]) for r in rs if r.get(k) is not None], dtype=torch.float64)
                if v.numel() == 0:
                    cells.append("-")
                elif v.numel() == 1:
                    cells.append(f"{v.item():.4g}")
                else:
                    cells.append(f"{v.mean().item():.4g} ± {v.std().item():.2g}")
            lines.append(f"| {m} | {len(rs)} | " + " | ".join(cells) + " |")
        return "\n".join(lines)
