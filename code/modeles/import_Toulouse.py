from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rasterio.windows import Window
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet
from TlseHypDataSet.utils.dataset import DisjointDataSplit


class ToulouseData:
    def __init__(self, path, images=None):
        self.path = path
        self.images = images
        # remplis par get_data_loaders, utilisés par les fonctions d'affichage
        self.dataset = None
        self.loaders = {}

    def get_data_loaders(self, pred_mode='pixel', patch_size=1, batch_size=1024):
        if pred_mode not in ['pixel', 'patch']:
            raise ValueError("pred_mode must be either 'pixel' or 'patch'")
        elif (pred_mode == 'pixel' and patch_size == 1) or (pred_mode == 'patch' and patch_size > 3):
            dataset = TlseHypDataSet(self.path, pred_mode=pred_mode, patch_size=patch_size, data_on_gpu=True, images=self.images)
        else:
            raise ValueError("Problème de paramètres")

        # Load the first standard ground truth split
        ground_truth_split = DisjointDataSplit(dataset, split=dataset.standard_splits[0])
        print(ground_truth_split.sets_)

        train_loader = torch.utils.data.DataLoader(     # sample taille (B, 64, 64, n_bandes)
            ground_truth_split.sets_['train'],          # labels taille (B, 64, 64)
            shuffle=True,
            batch_size=batch_size
            )
        val_loader = torch.utils.data.DataLoader(
            ground_truth_split.sets_['validation'],
            batch_size=batch_size
        )
        test_loader = torch.utils.data.DataLoader(
            ground_truth_split.sets_['test'],
            batch_size=batch_size
        )
        labeled_loader = torch.utils.data.DataLoader(
            ground_truth_split.sets_['labeled_pool'],
            batch_size=batch_size
        )
        unlabeled_loader = torch.utils.data.DataLoader(
            ground_truth_split.sets_['unlabeled_pool'],
            batch_size=batch_size
        )

        # sauvegarde pour les fonctions d'affichage
        self.dataset = dataset
        self.loaders = {
            'train': train_loader,
            'validation': val_loader,
            'test': test_loader,
            'labeled_pool': labeled_loader,
            'unlabeled_pool': unlabeled_loader,
        }
        return train_loader, val_loader, test_loader, labeled_loader, unlabeled_loader, dataset

    def _verifie_charge(self):
        if self.dataset is None:
            raise RuntimeError("Appeler get_data_loaders() avant les fonctions d'affichage.")

    def affiche_sets(self):
        """Affiche pour chaque set : nb d'échantillons, nb de batches, shapes, labels du 1er batch."""
        self._verifie_charge()
        for name, loader in self.loaders.items():
            print(f"\n=== {name} ===")
            print(f"  nb echantillons : {len(loader.dataset)}")
            print(f"  nb batches      : {len(loader)}")
            if len(loader.dataset) == 0:
                print("  pool vide, pas de batch")
                continue
            sample, gt = next(iter(loader))
            print(f"  sample (1er batch) : shape={tuple(sample.shape)}  dtype={sample.dtype}")
            print(f"  labels (1er batch) : shape={tuple(gt.shape)}  dtype={gt.dtype}")
            print(f"  min/max sample     : {sample.min().item():.4f} / {sample.max().item():.4f}")
            uniq, counts = torch.unique(gt, return_counts=True)
            d = dict(zip(uniq.tolist(), counts.tolist()))
            items = list(d.items())
            print(f"  labels presents (1er batch) : {dict(items[:25])}" + (f" ... (+{len(items)-25} classes)" if len(items) > 25 else ""))

    def get_combos(self, wv):
        """Combinaisons de bandes (indices 0-based dans wv).
        wv : longueurs d'onde (µm) dans lesquelles on cherche les bandes les plus proches."""
        def bande(lb):
            """Index (0-based) de la bande la plus proche d'une longueur d'onde en µm."""
            return int(np.argmin(np.abs(wv - lb)))

        wv_rgb = np.array(self.dataset.wv_)[list(self.dataset.rgb_bands)]
        return {
            'RGB naturel':              [bande(0.64), bande(0.55), bande(0.46)],
            'RGB (rgb_bands, bibliothèque)': [bande(lb) for lb in wv_rgb],
            'CIR (végétation en rouge)': [bande(0.85), bande(0.64), bande(0.55)],
            'SWIR + NIR + R':           [bande(1.60), bande(0.85), bande(0.64)],
            'SWIR2 + SWIR1 + NIR':      [bande(2.20), bande(1.60), bande(0.85)],
        }

    def choix_bandes(self, wv, couleur):
        """Renvoie une liste de (nom, indices de bandes).
        couleur : nom d'une combinaison de get_combos, 'all' (toutes les combinaisons)
                  ou liste de 1 ou 3 longueurs d'onde en µm."""
        combos = self.get_combos(wv)
        if isinstance(couleur, str):
            if couleur == 'all':
                return list(combos.items())
            return [(couleur, combos[couleur])]
        return [(f'{list(couleur)} µm', [int(np.argmin(np.abs(wv - lb))) for lb in couleur])]

    def lit_labels(self, image, window=None):
        """Masque booleen (H, W) des pixels labelises (label != 0) de l'image d'indice `image`."""
        gt_raster = self.dataset.gt_rasters['Material'][image][1]
        return gt_raster.read(1, window=window) != 0

    def affiche_images(self, couleur='all', image='all', taille='all', label=False):
        """Affiche les images chargées (dataset.image_rasters).
        couleur : voir choix_bandes (nom, 'all' ou longueurs d'onde en µm).
        image : 'all' pour la mosaique de toutes les images (un seul graphique),
                ou l'indice (int) d'une seule image.
        taille : 'all' ou [ligne, colonne, hauteur, largeur] (voir affiche_img),
                 seulement pour une image seule.
        label : True pour entourer en rouge les pixels labelisés."""
        self._verifie_charge()
        if not (image == 'all' or (isinstance(image, int) and not isinstance(image, bool))):
            raise ValueError("image doit être 'all' ou un entier (indice de l'image).")
        wv = np.array(self.dataset.wv_)   # longueurs d'onde en µm
        if image == 'all':
            if taille != 'all':
                raise ValueError("taille n'est utilisable que pour une image seule.")
            for nom, bds in self.choix_bandes(wv, couleur):
                self.affiche_mosaique(bds, f"Assemblage georeference ({len(self.dataset.image_rasters)} tuiles) - {nom}", label)
        else:
            img = self.dataset.image_rasters[image]
            window = Window(taille[1], taille[0], taille[3], taille[2]) if taille != 'all' else None
            masque = self.lit_labels(image, window) if label else None
            for nom, bds in self.choix_bandes(wv, couleur):
                self.affiche_img(img, bds, f'{Path(img.name).stem} — {nom}', taille, masque)

    def construis_mosaique(self, bandes, label=False):
        """Construit la mosaique georeferencee sans rien afficher.
        Renvoie (mosaique, bounds_utm, masque) ; masque = pixels labelises (H, W), None si label=False.
        Chevauchements autorises : sur la zone commune, on garde le premier raster
        (ordre de dataset.image_rasters) qui contient des donnees valides
        (un pixel tout a zero est du no-data et ne masque pas les tuiles suivantes)."""
        if len(np.atleast_1d(bandes)) != 3:
            raise ValueError('La mosaique demande 3 bandes.')
        idx = [i + 1 for i in np.atleast_1d(bandes)]
        rasters = self.dataset.image_rasters

        # meme CRS (UTM 31N / WGS-84) et meme resolution (1 m) pour toutes les tuiles
        res_x, res_y = rasters[0].res
        xmin = min(r.bounds.left for r in rasters)
        xmax = max(r.bounds.right for r in rasters)
        ymin = min(r.bounds.bottom for r in rasters)
        ymax = max(r.bounds.top for r in rasters)
        H = int(round((ymax - ymin) / res_y))
        W = int(round((xmax - xmin) / res_x))

        mosaique = np.zeros((3, H, W), dtype=np.uint8)
        occupe = np.zeros((H, W), dtype=bool)   # pixels deja poses par une tuile precedente
        masque = np.zeros((H, W), dtype=bool) if label else None   # pixels labelises

        for k, r in enumerate(rasters):
            data = r.read(indexes=idx).astype(np.float32) / 10000
            lo, hi = np.percentile(data, (2, 98))
            t = (np.clip((data - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

            # offset pixel de la tuile dans la mosaique (origine rasterio = coin haut-gauche)
            c0 = int(round((r.bounds.left - xmin) / res_x))
            l0 = int(round((ymax - r.bounds.top) / res_y))
            h, w = t.shape[1:]

            valide = (t != 0).any(axis=0) & ~occupe[l0:l0+h, c0:c0+w]
            mosaique[:, l0:l0+h, c0:c0+w][:, valide] = t[:, valide]
            if label:
                masque[l0:l0+h, c0:c0+w][valide] = self.lit_labels(k)[valide]
            occupe[l0:l0+h, c0:c0+w] |= valide

        return mosaique, (xmin, ymin, xmax, ymax), masque

    def affiche_mosaique(self, bandes, titre='', label=False):
        """Construit puis affiche la mosaique georeferencee. Renvoie (mosaique, bounds_utm)."""
        mosaique, bnds, masque = self.construis_mosaique(bandes, label)
        H, W = mosaique.shape[1:]
        plt.figure(figsize=(W / 400, H / 400))
        plt.imshow(mosaique.transpose(1, 2, 0))
        if label and masque.any():
            plt.contour(masque, levels=[0.5], colors='red', linewidths=1)
        plt.title(titre)
        plt.axis('off')
        plt.show()
        return mosaique, bnds

    def affiche_img(self, img, bandes, titre='', taille='all', masque=None):
        """Affiche l'image pour 1 bande (niveaux de gris)
        ou 3 bandes (composite couleur).
        bandes : indices 0-based, comme pour patch[idx].
        taille : 'all' pour l'image entière, ou [ligne, colonne, hauteur, largeur]
                 (coin haut-gauche puis dimensions du crop).
        masque : None, ou masque booleen (h, w) des pixels labelisés, entourés en rouge."""
        idx = list(np.atleast_1d(bandes))
        if len(idx) not in (1, 3):
            raise ValueError('Il faut 1 ou 3 bandes.')

        window = Window(taille[1], taille[0], taille[3], taille[2]) if taille != 'all' else None
        data = img.read(indexes=[i + 1 for i in idx], window=window).astype(np.float32) / 10000
        lo, hi = np.percentile(data, (2, 98))
        data = np.clip((data - lo) / (hi - lo), 0, 1)

        h, w = data.shape[1:]
        if h >= w:
            figsize = (10, 10 * h / w)
        else:
            figsize = (10 * w / h, 10)
        plt.figure(figsize=figsize)
        if len(idx) == 1:
            plt.imshow(data[0], cmap='gray')
            plt.colorbar(label='Réflectance normalisée')
        else:
            plt.imshow(data.transpose(1, 2, 0))
        if masque is not None and masque.any():
            plt.contour(masque, levels=[0.5], colors='red', linewidths=1)
        plt.title(titre)
        plt.axis('off')
        plt.show()

    def affiche_spectre(self, row, col, image=0):
        """Spectre du pixel (row, col) de l'image d'indice `image` (position : ligne, colonne)."""
        self._verifie_charge()
        dataset = self.dataset
        img = dataset.image_rasters[image]
        pixel = img.read(window=Window(col, row, 1, 1)).squeeze().astype(np.float32) / 10000
        wv = np.array(dataset.wv_)
        bonnes = dataset.bbl_.astype(bool)

        # échelle y du panneau de gauche : amplitude des bandes valides
        ymin, ymax = pixel[bonnes].min(), pixel[bonnes].max()
        marge = 0.05 * (ymax - ymin)

        # NaN hors du masque : matplotlib coupe la courbe, pas besoin de découper en segments
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.plot(wv, np.where(bonnes, pixel, np.nan), color='tab:blue')
        ax1.set_xlim(wv.min(), wv.max())
        ax1.set_ylim(ymin - marge, ymax + marge)
        ax1.set_title('Bandes valides')
        ax1.set_xlabel("Longueur d'onde (µm)")
        ax1.set_ylabel('Réflectance')

        ax2.plot(wv, np.where(bonnes, pixel, np.nan), color='tab:blue')
        ax2.plot(wv, np.where(~bonnes, pixel, np.nan), color='red')
        ax2.set_title('Spectre complet')
        ax2.set_xlabel("Longueur d'onde (µm)")

        # étiquette du pixel dans le ground truth (0 = pas d'étiquette)
        gt_raster = dataset.gt_rasters['Material'][image][1]
        label = int(gt_raster.read(window=Window(col, row, 1, 1)).squeeze())
        titre = f'Spectre du pixel ({row}, {col}) — {Path(img.name).stem}'
        titre += f' — {dataset.land_cover_nomenclature[label]}' if label != 0 else " — pas d'étiquette"

        plt.suptitle(titre)
        plt.tight_layout()

        plt.show()

    def affiche_patch(self, set_name='train', i=0, couleur='RGB naturel', annotes=True):
        """Affiche le patch i du 1er batch du set `set_name` (patch_size x patch_size pixels).
        set_name : 'train', 'validation', 'test', 'labeled_pool' ou 'unlabeled_pool'
                   (attention : 'train' est mélangé, le batch change à chaque appel).
        couleur : voir choix_bandes (nom, 'all' ou longueurs d'onde en µm).
                  Les indices de bandes sont ceux des bandes valides (310), pas des 420.
        annotes : entoure en rouge les pixels annotés (label différent de 0 = fond et 40 = non labelisé)."""
        self._verifie_charge()
        sample, gt = next(iter(self.loaders[set_name]))   # sample (B, H, W, n_bandes valides), gt (B, H, W)
        wv = np.array(self.dataset.wv_)[self.dataset.bbl_.astype(bool)]   # longueurs d'onde valides
        patch = sample[i].cpu().numpy()
        labels = gt[i].cpu().numpy()
        masque = (labels != 0) & (labels != 40)

        for nom, bds in self.choix_bandes(wv, couleur):
            if len(bds) not in (1, 3):
                raise ValueError('Il faut 1 ou 3 bandes.')
            data = patch[:, :, bds]
            lo, hi = np.percentile(data, (2, 98))
            data = np.clip((data - lo) / (hi - lo), 0, 1)

            plt.figure(figsize=(6, 6))
            if len(bds) == 1:
                plt.imshow(data[:, :, 0], cmap='gray')
                plt.colorbar(label='Réflectance normalisée')
            else:
                plt.imshow(data)
            if annotes and masque.any():
                plt.contour(masque, levels=[0.5], colors='red', linewidths=1)
            plt.title(f'Patch {i} ({set_name}) — {nom}')
            plt.axis('off')
            plt.show()
