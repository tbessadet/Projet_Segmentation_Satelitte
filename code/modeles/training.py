import copy
import inspect
import pathlib
import time

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch import nn
from tqdm.auto import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _auc_ap_classe(yk, sk):
    """ROC AUC et average precision pour une classe contre les autres. NaN si une seule valeur présente."""
    if yk.min() == yk.max():
        return np.nan, np.nan
    return roc_auc_score(yk, sk), average_precision_score(yk, sk)

def auc_ap_macro(proba, y_true):
    """Moyenne macro de ROC AUC et average precision, sur les classes présentes dans y_true."""
    aucs, aps = [], []
    for k in range(proba.shape[1]):
        auc, ap = _auc_ap_classe((y_true == k).astype(int), proba[:, k])
        if not np.isnan(auc):
            aucs.append(auc)
            aps.append(ap)
    return float(np.mean(aucs)), float(np.mean(aps))

def stats_par_classe(proba, y_true, classes_data):
    '''DataFrame : une ligne par classe + une ligne "moyenne" ; colonnes : loss, accuracy, F1, ROC AUC, average precision'''
    pred = proba.argmax(axis=1)
    lignes = []
    for k in range(len(classes_data)):
        masque = y_true == k
        yk = masque.astype(int)
        auc, ap = _auc_ap_classe(yk, proba[:, k]) if masque.any() else (np.nan, np.nan)
        lignes.append({
            "loss":              -np.log(np.clip(proba[masque, k], 1e-12, None)).mean() if masque.any() else np.nan,
            "accuracy":          (pred[masque] == k).mean() if masque.any() else np.nan,
            "F1":                f1_score(yk, (pred == k).astype(int), zero_division=0),
            "ROC AUC":           auc,
            "average precision": ap,
        })
    df = pd.DataFrame(lignes, index=classes_data)
    df.loc["moyenne (macro)"] = df.mean()
    return df

def log_confusion_probas(proba, y_true, classes_data):
    '''Dans le run MLflow actif : matrice de confusion (image) et stats par classe (table) en artefacts'''
    pred = proba.argmax(axis=1)
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(confusion_matrix(y_true, pred, labels=np.arange(len(classes_data))), display_labels=classes_data).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_title("Matrice de confusion (validation)")
    fig.tight_layout()
    mlflow.log_figure(fig, "matrice_confusion_val.png")
    plt.close(fig)       # évite l'affichage de la figure dans la cellule
    df = stats_par_classe(proba, y_true, classes_data).round(4).rename_axis("classe").reset_index()
    mlflow.log_table(df, "stats_par_classe_val.json")

@torch.no_grad()
def evaluer_pixels(model, x, y, batch_size=8):
    """Renvoie (loss moyenne, accuracy) sur les pixels labellisés uniquement."""
    model.eval()
    critere_sum = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    total_loss, n_total, correct = 0.0, 0, 0
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].permute(0, 3, 1, 2)
        yb = y[i:i + batch_size]
        n_lab = (yb != 0).sum().item()
        if n_lab == 0:
            continue
        yhat = model(xb)
        total_loss += critere_sum(yhat, yb).item()
        n_total += n_lab
        correct += ((yhat.argmax(1) == yb) & (yb != 0)).sum().item()
    return total_loss / n_total, correct / n_total


@torch.no_grad()
def probas_pixels(model, x, y, batch_size=8):
    """Renvoie (proba (M, K-1), y (M,)) pour les pixels labellisés.
    Les probabilités sont renormalisées sur les classes 1..K-1 (la classe 0 n'est jamais une vraie réponse),
    donc elles somment à 1 par ligne. Labels ramenés de 1..K-1 à 0..K-2."""
    model.eval()
    P, Y = [], []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].permute(0, 3, 1, 2)
        yb = y[i:i + batch_size]
        masque = yb != 0
        if masque.sum() == 0:
            continue
        probs = model(xb).softmax(dim=1).permute(0, 2, 3, 1)[masque]   # (M, K)
        probs = probs[:, 1:]                                            # on retire la classe 0
        probs = probs / probs.sum(dim=1, keepdim=True)                  # renormalisation : somme = 1
        P.append(probs.cpu())
        Y.append(yb[masque].cpu() - 1)                                  # 1..K-1 -> 0..K-2
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def fit_torch(model, x, y, x_val, y_val, EPOCH=60, lr=1e-3, batch_size=8, patience=8, eps=1e-4,
              weight_decay=0.0, lr_decay=1.0):
    # x : (N, 64, 64, bandes) ; y : (N, 64, 64) avec 0 = non labellisé
    # momentum est gardé uniquement pour que mlflow_load puisse le logger
    optimiseur = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiseur, gamma=lr_decay)
    critere = nn.CrossEntropyLoss(ignore_index=0)
    perf_fit, min_loss, best_state, wait = [], float("inf"), None, 0

    barre_epoch = tqdm(range(EPOCH), desc="Epochs")
    for epoch in barre_epoch:
        model.train()
        somme_loss, n_total, correct = 0.0, 0, 0
        perm = torch.randperm(len(x), device=x.device)

        for i in range(0, len(x), batch_size):
            idx = perm[i:i + batch_size]
            xb = x[idx].permute(0, 3, 1, 2)     # (B, bandes, 64, 64)
            yb = y[idx]

            n_lab = (yb != 0).sum()
            if n_lab == 0:
                continue

            yhat = model(xb)
            loss = critere(yhat, yb)
            optimiseur.zero_grad()
            loss.backward()
            optimiseur.step()

            somme_loss += loss.detach() * n_lab
            n_total += n_lab
            correct += ((yhat.argmax(1) == yb) & (yb != 0)).sum()

        scheduler.step()
        train_loss = (somme_loss / n_total).item()
        train_acc = (correct / n_total).item()

        val_loss, val_acc = evaluer_pixels(model, x_val, y_val, batch_size)

        perf_fit.append([train_loss, train_acc, val_loss, val_acc])
        if mlflow.active_run():
            mlflow.log_metrics({"train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
                                "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4)}, step=epoch)

        barre_epoch.set_postfix(loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}", val_acc=f"{val_acc:.4f}")

        if val_loss < min_loss - eps:
            wait, min_loss = 0, val_loss
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                tqdm.write(f"Early stop at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    model.eval()
    print(f"Stop apres {len(perf_fit)} epochs : val_loss={min_loss:.4f}")
    return perf_fit

def mlflow_load(model, name, X_train_ml, y_train_ml, X_val_ml, y_val_ml, classes_data, strategie="", impl="", fit=fit_torch, evaluer=evaluer_pixels, probabilites=probas_pixels, archi=None, cellule=None, **params):
    print(f"=== {name} ===")
    torch.manual_seed(42)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Paramètres : {n_params:,} (entraînables : {n_train:,})")

    defauts_torch = {k: v.default for k, v in inspect.signature(fit).parameters.items()
                 if v.default is not inspect.Parameter.empty}
    hyper = {**defauts_torch, **params}

    with mlflow.start_run(run_name=f"{impl} {name}"):
        # --- Contexte : paramètres, hyperparamètres, tags
        mlflow.log_params({**hyper, "modele": name, "implementation": impl, "seed": 42,
                           "n_params": n_params, "n_params_entrainables": n_train,
                           "n_train": len(X_train_ml), "n_val": len(X_val_ml)})
        mlflow.set_tags({"strategie": strategie, "device": str(device),
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})

        # --- Code : fichier source du modèle, architecture, fonction d'entraînement
        try:
            fichier_modele = inspect.getsourcefile(type(model))
            mlflow.log_text(pathlib.Path(fichier_modele).read_text(encoding="utf-8"),
                            pathlib.Path(fichier_modele).name)   # ex. CNN_Pytorch.py, Transformers_LTAE_like.py
        except (TypeError, OSError):                             # modèle défini dans le notebook
            mlflow.log_text(cellule if cellule is not None else str(model), "cellule_modeles_torch.py")
            # _ih[-1] n'existe pas ici : _ih est propre au noyau IPython, mlflow_load est importée depuis un module
        mlflow.log_text(archi if archi is not None else str(model), "architecture.py")
        mlflow.log_text(inspect.getsource(fit), "fit_torch.py")

        # --- Entraînement
        t0 = time.time()
        perf_fit = fit(model, X_train_ml, y_train_ml, X_val_ml, y_val_ml, **params)
        temps = time.time() - t0

        # --- Métriques sur la validation (modèle = meilleurs poids restaurés)
        proba, y_np = probabilites(model, X_val_ml, y_val_ml)
        pred = proba.argmax(axis=1)
        val_loss, val_acc = evaluer(model, X_val_ml, y_val_ml)

        perf = np.array(perf_fit)                  # colonnes : train_loss, train_acc, val_loss, val_acc
        best = int(perf[:, 2].argmin())

        mlflow.log_metrics({
            "best_val_loss": round(val_loss, 4),
            "val_OA": round(val_acc, 4),                                         # overall accuracy
            "val_f1_macro": round(f1_score(y_np, pred, average="macro"), 4),
            "train_loss_at_best": round(perf[best, 0], 4),
            "train_acc_at_best": round(perf[best, 1], 4),
            "gap_acc_train_val": round(perf[best, 1] - perf[best, 3], 4),       # écart de sur-apprentissage
            "best_epoch": best + 1,
            "epochs": len(perf_fit),
            "early_stopped": int(len(perf_fit) < hyper["EPOCH"]),
            "temps_min": round(temps / 60, 2),
            "temps_par_epoch_s": round(temps / len(perf_fit), 2),
            "val_roc_auc": round(auc_ap_macro(proba, y_np)[0], 4),
            "val_avg_precision": round(auc_ap_macro(proba, y_np)[1], 4),
        })

        # --- Artefacts : matrice de confusion et stats par classe
        log_confusion_probas(proba, y_np, classes_data)
    
    return perf_fit, temps

