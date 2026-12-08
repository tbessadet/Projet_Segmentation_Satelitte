"""Tests techniques (données SYNTHÉTIQUES). Ils vérifient formes, propriétés mathématiques et intégration avec le code du camarade ;
ils NE valident PAS la pertinence expérimentale des méthodes sur les données réelles.

Lancer depuis le dossier code/ :
    python -m pytest tests/test_embeddings.py -q          (si pytest est installé)
    python tests/test_embeddings.py                       (sinon : exécuteur intégré)
Dépendances : torch, numpy, scikit-learn ; segmentation_models_pytorch pour le test d'intégration (sinon ignoré).
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch import nn

from embeddings import (DEFAULT_EDGES_UM, NAMES, CurrentTokenizer, DOFAEmbedding, DynamicPatchEmbed,
                        EmbeddingSemSeg, PCAEmbedder, SatMAEGroupEmbedding, SpectralBackbone, SpectralGPTEmbedding,
                        build_embedder, groups_from_wavelength_edges, sincos_encoding)
from embeddings import evaluation as ev

C = 310
WL = np.linspace(0.40, 2.50, C) * 100.0      # échelle pipeline (nm/10)


def make_x(B=2, H=16, W=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, C, H, W, generator=g)


def all_embedders(dim=32, pca_data=None):
    """Les 5 embedders ; la PCA est ajustée sur `pca_data` (N, C) ou, à défaut, sur du bruit gaussien."""
    for name in NAMES:
        e = build_embedder(name, WL, dim=dim)
        if name == "pca":
            g = torch.Generator().manual_seed(1)
            e.fit_from_pixels(pca_data if pca_data is not None else torch.randn(600, C, generator=g))
        yield name, e


# ---------------------------------------------------------------- base
def test_sincos_matches_colleague_ltae():
    from modeles.train_semseg import LTAE
    n = 64
    ltae = LTAE(n=n, n_head=8, d_k=8)
    pos = torch.tensor(WL[:31], dtype=torch.float32)
    assert torch.allclose(sincos_encoding(pos, n, T=1000.0), ltae.pos_enc(pos), atol=1e-6)


def test_groups_partition():
    groups = groups_from_wavelength_edges(WL, DEFAULT_EDGES_UM)
    assert sorted(i for g in groups for i in g) == list(range(C))
    assert len(groups) == len(DEFAULT_EDGES_UM) + 1


def test_contract_shapes_and_finite():
    x = make_x()
    for name, e in all_embedders():
        e.eval()
        with torch.no_grad():
            t = e(x)
        B, _, H, W = x.shape
        assert t.shape == (B, H // e.patch, W // e.patch, e.n_tokens, e.dim), (name, tuple(t.shape))
        assert e.pos.shape == (e.n_tokens,), name
        assert torch.isfinite(t).all(), name
        assert e.output_shape(H, W) == tuple(t.shape[1:]), name


def test_wrong_input_raises():
    e = CurrentTokenizer(WL, dim=16)
    try:
        e(torch.randn(1, C - 1, 4, 4))
    except ValueError:
        return
    raise AssertionError("ValueError attendue")


# ---------------------------------------------------------------- M0 : identique au code du camarade
def test_current_tokenizer_equals_colleague_encoder():
    from modeles.train_semseg import SpectralEncoder
    d, k = 64, 10
    theirs = SpectralEncoder(WL, d=d, k=k).eval()
    mine = SpectralBackbone(CurrentTokenizer(WL, dim=d, k=k), n_layers=1, n_head=8, dropout=0.1).eval()
    mine.embedder.tok.load_state_dict(theirs.tok.state_dict())
    mine.embedder.norm.load_state_dict(theirs.norm.state_dict())
    mine.mix.load_state_dict(theirs.mix.state_dict())
    mine.pool.load_state_dict(theirs.pool.state_dict())
    x = make_x(B=2, H=8, W=8)
    with torch.no_grad():
        a, b = theirs(x), mine(x)
    assert a.shape == b.shape == (2, d, 8, 8)
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())


# ---------------------------------------------------------------- M1 : PCA
def test_pca_matches_numpy_and_streaming():
    g = torch.Generator().manual_seed(0)
    Z = torch.randn(800, 5, generator=g)
    A = torch.randn(5, C, generator=g)
    X = Z @ A + 0.01 * torch.randn(800, C, generator=g)
    e = PCAEmbedder(WL, n_components=8, dim=16).fit_from_pixels(X)
    Xn = X.double().numpy()
    ref = np.sort(np.linalg.eigvalsh(np.cov(Xn.T)))[::-1][:8]
    assert np.allclose(e.explained_variance.numpy(), ref, rtol=1e-3), (e.explained_variance.numpy(), ref)
    assert float(e.explained_variance_ratio[:5].sum()) > 0.99          # rang 5 + bruit faible
    G = e.components @ e.components.T
    assert torch.allclose(G, torch.eye(8), atol=1e-4)                  # composantes orthonormées
    # flux = tout d'un coup (mêmes moments) ; x au format loader : (B, H, W, C)
    batches = [(X[i:i + 200].reshape(2, 10, 10, C), None) for i in range(0, 800, 200)]
    e2 = PCAEmbedder(WL, n_components=8, dim=16).fit_from_loader(batches, drop_nodata=False)
    assert torch.allclose(e.mean, e2.mean, atol=1e-5)
    assert torch.allclose(e.explained_variance, e2.explained_variance, rtol=1e-3)


def test_pca_unfitted_raises_and_nodata_excluded():
    e = PCAEmbedder(WL, n_components=4, dim=8)
    try:
        e(make_x(1, 4, 4))
        raise AssertionError("RuntimeError attendue")
    except RuntimeError:
        pass
    g = torch.Generator().manual_seed(0)
    X = torch.randn(400, C, generator=g) + 3.0
    X_with_zeros = torch.cat([X, torch.zeros(200, C)])
    batches = [(X_with_zeros.reshape(6, 10, 10, C), None)]
    e.fit_from_loader(batches, drop_nodata=True)
    assert torch.allclose(e.mean, X.mean(0), atol=1e-4)                # pixels nuls ignorés


# ---------------------------------------------------------------- M2 : SatMAE group
def test_satmae_group_independence_and_shapes():
    groups = groups_from_wavelength_edges(WL, DEFAULT_EDGES_UM)
    e = SatMAEGroupEmbedding(WL, groups, dim=32).eval()
    x = make_x(B=1, H=8, W=8)
    x2 = x.clone()
    j = 2
    x2[:, groups[j][0]] += 1.0
    with torch.no_grad():
        a, b = e(x), e(x2)
    for g in range(len(groups)):
        same = torch.equal(a[..., g, :], b[..., g, :])
        assert same == (g != j), f"groupe {g}: dépendance inattendue/absente"
    # patch>1 + encodage [x, y, groupe]
    e4 = SatMAEGroupEmbedding(WL, groups, dim=32, patch=4, spatial_pos=True).eval()
    with torch.no_grad():
        t = e4(make_x(B=2, H=16, W=16))
    assert t.shape == (2, 4, 4, len(groups), 32)
    assert e4.dx * 2 + e4.dg == 32


def test_satmae_bad_groups():
    for bad in ([[0, 1], [1, 2]], [list(range(C - 1))], [[]]):
        try:
            SatMAEGroupEmbedding(WL, bad, dim=16)
        except ValueError:
            continue
        raise AssertionError(f"ValueError attendue pour {bad[:1]}")


# ---------------------------------------------------------------- M3 : SpectralGPT
def test_spectralgpt_equals_conv1d_when_p1():
    d, k = 16, 10
    e = SpectralGPTEmbedding(WL, dim=d, p=1, k=k).eval()
    with torch.no_grad():
        e.spectral_pos.zero_()
    conv = nn.Conv1d(1, d, k, stride=k)
    with torch.no_grad():
        conv.weight.copy_(e.proj.weight.view(d, 1, k))
        conv.bias.copy_(e.proj.bias)
    x = make_x(B=2, H=4, W=4)
    with torch.no_grad():
        t = e(x)
        ref = conv(x.permute(0, 2, 3, 1).reshape(-1, 1, C)).transpose(1, 2).reshape(2, 4, 4, C // k, d)
    assert torch.allclose(t, ref, atol=1e-5)


def test_spectralgpt_token_locality_and_errors():
    e = SpectralGPTEmbedding(WL, dim=16, p=4, k=5, spatial_size=(16, 16)).eval()
    x = make_x(B=1, H=16, W=16)
    x2 = x.clone()
    x2[:, 20:25] += 1.0                                                  # bandes du token spectral n°4
    with torch.no_grad():
        a, b = e(x), e(x2)
    assert a.shape == (1, 4, 4, 62, 16)
    d = (a - b).abs().amax(dim=(0, 1, 2, 4))
    assert d[4] > 1e-4 and float(d.sum() - d[4]) < 1e-6
    try:
        SpectralGPTEmbedding(WL, k=7)                                    # 310 % 7 != 0
        raise AssertionError("ValueError attendue")
    except ValueError:
        pass
    try:
        e(make_x(B=1, H=8, W=8))                                         # grille 2x2 != grille apprise 4x4
        raise AssertionError("ValueError attendue")
    except ValueError:
        pass


# ---------------------------------------------------------------- M4 : DOFA dynamique
def test_dofa_hypernet_any_band_count():
    h = DynamicPatchEmbed(dim=16, patch=2, d_lambda=32, n_head=4)
    for c in (3, 50, 310):
        w, b = h(torch.tensor(WL[:c], dtype=torch.float32))
        assert w.shape == (16, c, 2, 2) and b.shape == (16,)
        assert torch.isfinite(w).all()


def test_dofa_shapes_and_permutation_equivariance():
    x = make_x(B=2, H=8, W=8)
    e = DOFAEmbedding(WL, dim=16, groups=None, d_lambda=32, n_head=4).eval()
    with torch.no_grad():
        assert e(x).shape == (2, 8, 8, 1, 16)                            # comportement publié : S = 1
    groups = groups_from_wavelength_edges(WL, DEFAULT_EDGES_UM)
    eg = DOFAEmbedding(WL, dim=16, groups=groups, d_lambda=32, n_head=4).eval()
    with torch.no_grad():
        assert eg(x).shape == (2, 8, 8, len(groups), 16)                 # adaptation : S = G
    # l'hyper-réseau ne dépend que des longueurs d'onde : permuter bandes ET longueurs d'onde ne change rien
    perm = torch.randperm(C, generator=torch.Generator().manual_seed(0))
    e_b = DOFAEmbedding(WL[perm.numpy()], dim=16, groups=None, d_lambda=32, n_head=4).eval()
    e_b.load_state_dict(e.state_dict())
    with torch.no_grad():
        assert torch.allclose(e(x), e_b(x[:, perm]), atol=1e-4)


# ---------------------------------------------------------------- aval commun : gradients + sur-apprentissage d'un batch
def test_backward_all_params_get_gradients():
    x = make_x(B=2, H=8, W=8)
    for name, e in all_embedders(dim=16):
        bb = SpectralBackbone(e, n_layers=1, n_head=4, dropout=0.0)
        bb(x).sum().backward()
        for pn, p in e.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (name, pn)


def test_overfit_one_batch_all_methods():
    """Test de santé : un seul batch à structure de bas rang (6 facteurs), labels = signes de 2 facteurs.
    La loss doit nettement baisser pour chaque embedder (la PCA est ajustée sur ce même batch synthétique)."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(3)
    Z = torch.randn(4, 8, 8, 6, generator=g)
    A = torch.randn(6, C, generator=g)
    x = (Z @ A + 0.1 * torch.randn(4, 8, 8, C, generator=g)).permute(0, 3, 1, 2).contiguous()
    y = (Z[..., 0] > 0).long() + 2 * (Z[..., 1] > 0).long()                          # 4 classes
    for name, e in all_embedders(dim=16, pca_data=x.permute(0, 2, 3, 1).reshape(-1, C)):
        bb = SpectralBackbone(e, n_layers=1, n_head=4, dropout=0.0)
        head = nn.Conv2d(16, 4, 1)
        opt = torch.optim.Adam(list(bb.parameters()) + list(head.parameters()), lr=1e-2)
        losses = []
        for _ in range(150):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(head(bb(x)), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < 0.8 * losses[0], (name, losses[0], losses[-1])


# ---------------------------------------------------------------- intégration avec fit/evaluate du camarade
def test_integration_with_colleague_fit():
    try:
        import segmentation_models_pytorch  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("segmentation_models_pytorch absent")
    from modeles.train_semseg import band_stats, evaluate, fit
    g = torch.Generator().manual_seed(0)

    def loader(n=3):
        return [(torch.rand(2, 32, 32, C, generator=g), torch.randint(0, 33, (2, 32, 32), generator=g))
                for _ in range(n)]
    train, val = loader(), loader(2)
    mean, std = band_stats(train, C)
    for name in NAMES:
        e = build_embedder(name, WL, dim=16, fit_loader=train, mean=mean, std=std)
        model = EmbeddingSemSeg(e, n_classes=32, n_head=4)
        with tempfile.TemporaryDirectory() as tmp:
            model, m, s, crit = fit(model, train, val, K=32, C=C, epochs=1, lr=1e-3, patience=1,
                                    ckpt_path=os.path.join(tmp, "ck.pt"))
        res = evaluate(model, val, crit, 32, m, s)
        assert 0.0 <= res["oa"] <= 1.0, name


# ---------------------------------------------------------------- évaluation
def test_linear_cka_properties():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2000, 10, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(10, 10, generator=g))
    assert abs(ev.linear_cka(X, 3.0 * X @ Q) - 1.0) < 1e-6              # invariance orthogonale + échelle
    Y = torch.randn(2000, 10, generator=g)
    assert ev.linear_cka(X, Y) < 0.1                                      # indépendants


def test_profile_noise_probe_and_table():
    e = CurrentTokenizer(WL, dim=16).eval()
    x = make_x(B=2, H=8, W=8)
    p = ev.profile_embedder(e, x)
    assert p["out_shape"] == (2, 8, 8, 31, 16) and p["params"] > 0 and p["ms_per_batch"] > 0
    assert ev.noise_sensitivity(e, x, sigma=0.1) > 0
    g = torch.Generator().manual_seed(0)
    centers = 5 * torch.randn(4, 20, generator=g)
    ytr, yva = torch.randint(0, 4, (600,), generator=g), torch.randint(0, 4, (300,), generator=g)
    Xtr, Xva = centers[ytr] + torch.randn(600, 20, generator=g), centers[yva] + torch.randn(300, 20, generator=g)
    r = ev.linear_probe(Xtr, ytr, Xva, yva, n_classes=4)
    assert r["probe_oa"] > 0.95
    t = ev.ResultsTable()
    t.add("a", 0, test_miou=0.3)
    t.add("a", 1, test_miou=0.4)
    t.add("b", 0, test_miou=0.5)
    md = t.to_markdown()
    assert "| a | 2 |" in md and "| b | 1 |" in md


def test_extract_pixel_features():
    e = CurrentTokenizer(WL, dim=8).eval()
    g = torch.Generator().manual_seed(0)
    loader = [(torch.rand(2, 8, 8, C, generator=g), torch.randint(0, 41, (2, 8, 8), generator=g)) for _ in range(3)]
    X, y = ev.extract_pixel_features(e, loader, torch.zeros(C), torch.ones(C), "cpu", "flatten", max_pixels=50)
    assert X.shape[1] == 31 * 8 and X.shape[0] == y.shape[0] <= 50
    assert int(y.min()) >= 0 and int(y.max()) <= 31                      # 0 et 40 exclus, labels décalés de 1
    X2, _ = ev.extract_pixel_features(e, loader, torch.zeros(C), torch.ones(C), "cpu", "mean", max_pixels=50)
    assert X2.shape[1] == 8


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except unittest.SkipTest as s:
            print(f"SKIP  {n}  ({s})")
        except Exception as ex:                      # noqa: BLE001
            failed += 1
            print(f"FAIL  {n}  -> {type(ex).__name__}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests exécutés sans échec")
    sys.exit(1 if failed else 0)
