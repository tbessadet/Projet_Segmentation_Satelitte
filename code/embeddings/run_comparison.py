"""Comparaison des embeddings dans des conditions identiques (protocole = celui de la cellule 26 du notebook).

Lancer depuis le dossier code/ (celui qui contient modeles/ ET embeddings/) :
    python -m embeddings.run_comparison --data-path "C:\\cours_code\\Projet_file_rouge\\code\\data" ^
        --methods current pca satmae_group spectralgpt dofa --seeds 0 1 2 --epochs 50
Sorties (dossier --out) : results.csv, results.md. Nécessite : torch, segmentation_models_pytorch, TlseHypDataSet, scikit-learn.
Même split (standard_splits[0]), mêmes hyperparamètres de `fit` pour toutes les méthodes ; seule la tokenisation change.
NON VALIDÉ sur les données réelles par l'auteur du code (voir README).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from modeles.train_semseg import band_stats, evaluate, fit, run_epoch

from .backbone import EmbeddingSemSeg
from .evaluation import ResultsTable, evaluate_embedder_intrinsic
from .registry import NAMES, build_embedder


def get_loaders(path, images, batch_size):
    from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet
    from TlseHypDataSet.utils.dataset import DisjointDataSplit
    dataset = TlseHypDataSet(path, pred_mode="patch", patch_size=64, data_on_gpu=True, images=images)
    split = DisjointDataSplit(dataset, split=dataset.standard_splits[0])
    mk = lambda name, shuffle=False: DataLoader(split.sets_[name], shuffle=shuffle, batch_size=batch_size)
    return mk("train", True), mk("validation"), mk("test"), dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--methods", nargs="+", default=list(NAMES), choices=NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--images", nargs="+", type=int, default=list(range(9)))
    ap.add_argument("--max-pixels", type=int, default=20000)
    ap.add_argument("--out", default="results_embeddings")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader, dataset = get_loaders(a.data_path, a.images, a.batch_size)
    wavelengths = np.asarray(dataset.wv_)[np.asarray(dataset.bbl_).astype(bool)] * 100.0   # nm/10, comme le notebook
    C, K = len(wavelengths), 32
    mean0, std0 = band_stats(train_loader, C)                  # TRAIN uniquement (même fonction que `fit`)
    table = ResultsTable()

    for method in a.methods:
        for seed in a.seeds:
            print(f"\n===== {method} | seed {seed} =====")
            torch.manual_seed(seed)
            np.random.seed(seed)
            emb = build_embedder(method, wavelengths, dim=a.dim, fit_loader=train_loader,
                                 mean=mean0, std=std0, device=device)
            model = EmbeddingSemSeg(emb, n_classes=K)
            n_params = sum(p.numel() for p in model.parameters())
            model, mean, std, crit = fit(model, train_loader, val_loader, K=K, C=C, epochs=a.epochs, lr=a.lr,
                                         patience=a.patience, ckpt_path=str(out / f"best_{method}_s{seed}.pt"))
            val = run_epoch(model, val_loader, crit, K, device, mean, std)
            test = evaluate(model, test_loader, crit, K, mean, std)
            row = dict(model_params=n_params, val_oa=val["oa"], val_miou=val["miou"],
                       test_oa=test["oa"], test_miou=test["miou"])
            row.update(evaluate_embedder_intrinsic(model.spec.embedder, train_loader, val_loader, mean, std,
                                                   device, K, max_pixels=a.max_pixels, seed=seed))
            row.pop("out_shape", None)
            table.add(method, seed, **row)
            table.to_csv(str(out / "results.csv"))
            (out / "results.md").write_text(table.to_markdown(), encoding="utf-8")
    print("\n" + table.to_markdown())


if __name__ == "__main__":
    main()
