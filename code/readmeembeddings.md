# README — Embeddings spectraux pour la segmentation hyperspectrale

## 1. Lancer l'expérience complète

L'objectif de ce module est de comparer cinq méthodes de représentation spectrale dans le cadre de la segmentation d'images hyperspectrales.

Le script permet de lancer automatiquement l'ensemble des méthodes sur les neuf images du dataset de Toulouse, avec plusieurs graines aléatoires.

### 1.1. Exécution

Depuis le dossier `code/` du projet, exécuter :

```bash
python -m embeddings.run_comparison \
    --data-path "$PWD/data" \
    --methods current pca satmae_group spectralgpt dofa \
    --seeds 0 1 2 \
    --epochs 50
```

Cette commande lance :

- Les cinq méthodes d'embedding ;
- Les neuf images du dataset `TlseHypDataSet` ;
- Trois graines aléatoires : 0, 1 et 2 ;
- Jusqu'à 50 époques d'entraînement par expérience.

**Important :** il ne faut pas ajouter le paramètre `--images` pour cette expérience. En son absence, le script sélectionne automatiquement les neuf images disponibles dans le dataset.

De même, les cinq méthodes sont déjà sélectionnées par défaut. Elles sont néanmoins indiquées explicitement dans la commande pour rendre l'expérience plus lisible.

### 1.2. Paramètres de l'expérience

Les principaux paramètres disponibles sont les suivants :

| Paramètre | Valeur utilisée | Description |
|---|---:|---|
| `--data-path` | `"$PWD/data"` | Chemin vers les données |
| `--images` | Toutes par défaut | Indices des images à utiliser |
| `--methods` | Les cinq méthodes | Méthodes d'embedding à comparer |
| `--seeds` | `0 1 2` | Graines aléatoires |
| `--epochs` | `50` | Nombre maximal d'époques |
| `--patience` | `50` par défaut | Patience pour l'arrêt anticipé |
| `--batch-size` | `8` par défaut | Taille des batchs |
| `--lr` | `0.001` par défaut | Taux d'apprentissage |
| `--dim` | `64` par défaut | Dimension des représentations |
| `--max-pixels` | `20000` par défaut | Nombre maximal de pixels échantillonnés pour certaines métriques d'évaluation |
| `--out` | `results_embeddings` par défaut | Dossier de sortie |

Les paramètres non indiqués dans la commande utilisent leurs valeurs par défaut.

Le paramètre `--max-pixels` concerne l'échantillonnage utilisé pour certaines métriques d'évaluation des représentations. Il ne limite pas le nombre de pixels utilisés pendant l'entraînement du modèle.

### 1.3. Résultats

À la fin de l'expérience, les résultats sont enregistrés dans le dossier `results_embeddings/` (sauf si un autre dossier est spécifié avec `--out`).

Les fichiers principaux sont :

- `results.csv` : tableau des résultats numériques, permettant une analyse complémentaire.
- `results.md` : tableau récapitulatif des performances et des métriques calculées.

Ces résultats permettent de comparer les méthodes selon plusieurs critères : performances de segmentation, complexité, coût de calcul et propriétés des représentations.

---

## 2. Organisation du code

Les développements liés aux embeddings sont regroupés dans `code/embeddings/`. Les tests associés se trouvent dans `code/tests/`.

### 2.1. Structure générale

```text
Projet_Segmentation_Satelitte/
│
├── code/
│   │
│   ├── embeddings/
│   │   ├── base.py
│   │   ├── registry.py
│   │   ├── current_tokenizer.py
│   │   ├── pca_embedding.py
│   │   ├── satmae_group.py
│   │   ├── spectralgpt_tokens.py
│   │   ├── dofa_dynamic.py
│   │   ├── backbone.py
│   │   ├── evaluation.py
│   │   └── run_comparison.py
│   │
│   ├── tests/
│   │   └── test_embeddings.py
│   │
│   ├── data/
│   │   └── images/
│   │       └── ...
│   │
│   └── ...
│
└── READMEembedding.md
```

### 2.2. Dossier `embeddings/`

Ce dossier contient les cinq méthodes de représentation spectrale, ainsi que les outils nécessaires à leur intégration et à leur comparaison.

| Fichier | Fonction |
|---|---|
| `base.py` | Définit l'interface commune des embeddings et les transformations nécessaires pour convertir les tokens en séquences utilisables par le L-TAE. |
| `registry.py` | Centralise l'enregistrement et la création des différentes méthodes d'embedding. |
| `current_tokenizer.py` | Implémente le tokenizer spectral de référence, correspondant à la méthode initialement utilisée dans le projet. |
| `pca_embedding.py` | Implémente une représentation spectrale fondée sur l'analyse en composantes principales (PCA). |
| `satmae_group.py` | Implémente une représentation par groupes de bandes spectrales, inspirée de SatMAE. |
| `spectralgpt_tokens.py` | Implémente une tokenisation spectrale inspirée de SpectralGPT. |
| `dofa_dynamic.py` | Implémente une projection spectrale dynamique inspirée de DOFA. |
| `backbone.py` | Assure l'intégration des embeddings dans le modèle de segmentation et gère notamment l'entraînement. |
| `evaluation.py` | Regroupe les métriques utilisées pour comparer les représentations et leurs propriétés. |
| `run_comparison.py` | Point d'entrée principal pour lancer les expériences sur le dataset et comparer les différentes méthodes. |

**Fichiers à connaître :**

- `base.py` : le contrat commun auquel doivent répondre les cinq méthodes.
- `registry.py` : la gestion et la sélection des méthodes.
- `backbone.py` : l'intégration des embeddings dans le modèle de segmentation.
- `evaluation.py` : le calcul des métriques.
- `run_comparison.py` : le lancement et l'organisation des expériences.

### 2.3. Dossier `tests/`

Ce dossier contient les tests automatisés des modules.

Le fichier `test_embeddings.py` vérifie notamment que les méthodes respectent les interfaces attendues, que les dimensions des tenseurs sont correctes et que les modules peuvent traiter des données synthétiques.

Ces tests permettent de vérifier le fonctionnement technique des implémentations indépendamment du chargement et de l'entraînement sur le dataset réel.

### 2.4. Dossier `data/`

Ce dossier contient les données hyperspectrales nécessaires au projet.

Le dataset utilisé est `TlseHypDataSet`, qui comprend neuf images de Toulouse accompagnées de leurs annotations.

Les fichiers `.hdr` contiennent les informations descriptives et spectrales des images, tandis que les fichiers `.bsq` contiennent les valeurs des pixels.

Le script de comparaison utilise automatiquement les neuf images lorsque le paramètre `--images` n'est pas renseigné.

---

## 3. Objectif et principe général des embeddings

### 3.1. Pourquoi utiliser des embeddings spectraux ?

Une image hyperspectrale ne contient pas uniquement trois canaux comme une image RGB classique. Chaque pixel possède un spectre composé de nombreuses bandes correspondant à différentes longueurs d'onde.

Dans notre cas, après le filtrage des bandes invalides (BBL), chaque pixel est représenté par un vecteur de **310 valeurs spectrales**.

On peut représenter une image sous la forme :

\[
X \in \mathbb{R}^{B \times C \times H \times W}
\]

avec :

- \(B\) : taille du batch ;
- \(C\) : nombre de bandes spectrales ;
- \(H\) : hauteur de l'image ;
- \(W\) : largeur de l'image.

L'objectif des embeddings est de transformer ces spectres en représentations numériques adaptées à l'apprentissage automatique.

Chaque méthode cherche à extraire ou organiser l'information spectrale d'une manière différente.

### 3.2. Qu'est-ce qu'un token spectral ?

Dans ce projet, les méthodes ne produisent pas nécessairement un seul vecteur par pixel. Elles peuvent produire plusieurs tokens spectraux pour chaque pixel.

Un token est une représentation vectorielle d'une partie du spectre ou d'une information spectrale transformée.

La sortie commune des modules est organisée comme suit :
$$
\[
E \in \mathbb{R}^{B \times H \times W \times S \times D}
\]
$$


où :

- \(B\) : taille du batch ;
- \(H,W\) : dimensions spatiales ;
- \(S\) : nombre de tokens spectraux par pixel ;
- \(D\) : dimension du vecteur représentant chaque token.

Dans notre configuration, la dimension des tokens est généralement :

\[
D=64
\]

Le nombre de tokens \(S\), en revanche, dépend de la méthode utilisée.

### 3.3. Pourquoi plusieurs tokens par pixel ?

Les bandes spectrales ne contiennent pas toutes la même information. Certaines méthodes regroupent les bandes consécutives, d'autres les regroupent en fonction de leurs longueurs d'onde, tandis que certaines utilisent une transformation statistique ou une projection dynamique.

L'idée est de conserver différentes composantes de l'information spectrale avant de les combiner.

Les tokens sont ensuite convertis en séquences :

\[
(B,H,W,S,D)
\rightarrow
(B \times H \times W,S,D)
\]

Cette transformation permet au modèle L-TAE de traiter chaque pixel comme une séquence de tokens spectraux.

### 3.4. Rôle du L-TAE

Les embeddings ne constituent pas à eux seuls le modèle de segmentation final.

Ils servent de représentation intermédiaire avant le L-TAE (*Lightweight Temporal Attention Encoder*), utilisé ici pour agréger les tokens.

Dans notre adaptation, le L-TAE applique un mécanisme d'attention sur l'axe des tokens spectraux.

Il combine les différentes représentations d'un pixel pour produire une représentation agrégée, qui peut ensuite être utilisée par le modèle de segmentation.

Le principe général est donc :

```text
Image hyperspectrale
        │
        ▼
Préparation des données
        │
        ▼
Embedding spectral
        │
        ▼
Plusieurs tokens par pixel
        │
        ▼
Transformation en séquences
        │
        ▼
L-TAE : agrégation par attention
        │
        ▼
Représentation par pixel
        │
        ▼
Modèle de segmentation
        │
        ▼
Carte de classes prédite
```

Il est important de distinguer les tokens produits par l'embedding de la représentation obtenue après leur agrégation par le L-TAE.

---

## 4. Présentation des cinq méthodes

Les cinq méthodes ont été implémentées pour respecter une interface commune et pouvoir être intégrées au même pipeline de segmentation.

Elles ne correspondent pas toutes à des modèles complets préentraînés. Certaines sont des adaptations inspirées d'architectures ou de publications existantes.

### 4.1. Current Tokenizer — méthode de référence

**Fichier :** `current_tokenizer.py`

Cette méthode reproduit le tokenizer spectral déjà présent dans le projet initial.

Le principe est de diviser le spectre en groupes de bandes consécutives.

Avec 310 bandes et une taille de groupe de 10 :

\[
S=\frac{310}{10}=31
\]

Chaque groupe de 10 bandes est ensuite transformé par une convolution 1D en un vecteur de dimension 64.

On obtient donc :

\[
E \in \mathbb{R}^{B \times H \times W \times 31 \times 64}
\]

Le module applique également :

- Une normalisation (`LayerNorm`) ;
- Un encodage positionnel sinusoïdal basé sur la longueur d'onde moyenne de chaque groupe.

**Intérêt :**

Cette méthode constitue la référence permettant de comparer les nouvelles représentations avec le tokenizer initial.

Elle conserve une représentation détaillée du spectre en produisant 31 tokens par pixel.

**Point particulier :**

La reproduction conserve également le comportement de l'implémentation originale concernant l'encodage positionnel. Le code actuel peut donc appliquer deux encodages positionnels au cours du traitement, selon le chemin d'exécution dans le L-TAE. Ce comportement a été conservé volontairement pour rester cohérent avec la référence initiale.

### 4.2. PCA Embedding

**Fichier :** `pca_embedding.py`

La PCA (*Principal Component Analysis*) est une méthode statistique de réduction de dimension.

Elle cherche à identifier les directions dans lesquelles les données présentent le plus de variance.

Dans notre cas, chaque pixel est initialement décrit par 310 bandes spectrales.

La PCA permet de transformer ce vecteur en un nombre réduit de composantes principales.

Avec la configuration utilisée :

\[
310 \rightarrow 30
\]

Chaque pixel est donc représenté par 30 scores PCA.

Ces scores sont ensuite transformés individuellement en vecteurs de dimension 64 grâce à des paramètres apprenables :

\[
e_j = score_j \times w_j+b_j
\]

La sortie respecte ainsi l'interface commune :

\[
E \in \mathbb{R}^{B \times H \times W \times 30 \times 64}
\]

**Apprentissage :**

La PCA elle-même est ajustée sur les données d'entraînement et n'est pas entraînée par rétropropagation.

En revanche, les paramètres \(w_j\) et \(b_j\) de la projection sont apprenables pendant l'entraînement du modèle de segmentation.

**Intérêt :**

Cette approche permet de réduire le nombre de composantes spectrales tout en conservant une représentation distincte pour chaque composante principale.

Elle fournit également une référence statistique classique face aux méthodes inspirées des architectures de deep learning.

**Point particulier :**

L'ajustement de la PCA utilise les spectres d'entraînement valides, en excluant les pixels complètement nuls. Cette étape doit être distinguée de la normalisation générale des bandes effectuée dans le pipeline.

### 4.3. SatMAE Group

**Fichier :** `satmae_group.py`

SatMAE (*Masked Autoencoders for Satellite Image Time Series*) est une approche fondée sur les architectures de type Transformer et l'apprentissage de représentations pour les données satellitaires.

Dans notre implémentation, l'idée retenue est d'organiser les bandes spectrales en groupes définis par leurs longueurs d'onde.

Les limites utilisées sont :

\[
(0.7,\ 1.0,\ 1.3,\ 1.8)\ \mu m
\]

Elles définissent cinq intervalles :

1. Longueurs d'onde inférieures à 0,7 µm ;
2. De 0,7 à 1,0 µm ;
3. De 1,0 à 1,3 µm ;
4. De 1,3 à 1,8 µm ;
5. Supérieures ou égales à 1,8 µm.

Chaque groupe possède sa propre convolution 2D de taille \(1 \times 1\), qui projette les bandes du groupe vers un vecteur de dimension 64.

Une information positionnelle liée au groupe est également ajoutée.

La sortie est :

\[
E \in \mathbb{R}^{B \times H \times W \times 5 \times 64}
\]

**Intérêt :**

Contrairement au regroupement de bandes consécutives de taille fixe, cette méthode organise les informations en fonction de régions spectrales définies par les longueurs d'onde.

Cela permet d'étudier si une représentation par grands groupes spectraux est pertinente pour la segmentation.

**Limites de l'implémentation :**

Cette implémentation est inspirée de SatMAE, mais elle ne reproduit pas l'ensemble de l'architecture originale.

En particulier :

- Il n'y a pas de préentraînement MAE ;
- Les limites spectrales sont définies pour notre expérience ;
- La taille spatiale des patches est fixée à 1 pixel ;
- Le module est entraîné dans le pipeline de segmentation, et non selon le protocole de préentraînement original de SatMAE.

Il faut donc parler d'une adaptation inspirée de SatMAE, et non d'un modèle SatMAE préentraîné.

### 4.4. SpectralGPT Tokens

**Fichier :** `spectralgpt_tokens.py`

SpectralGPT est une architecture proposée pour apprendre des représentations de données satellitaires hyperspectrales.

L'idée principale retenue dans notre implémentation est de transformer les bandes spectrales en tokens.

Comme pour le tokenizer de référence, les 310 bandes sont regroupées par blocs de 10 :

\[
310/10=31
\]

Chaque groupe est projeté dans un espace de dimension 64 au moyen d'une convolution 3D.

La configuration utilisée est :

- Taille du noyau : \((10,1,1)\) ;
- Pas de convolution adapté au regroupement spectral ;
- Taille spatiale du patch : \(1 \times 1\).

Le choix d'un patch spatial égal à 1 permet de conserver la résolution spatiale originale.

La sortie est :

\[
E \in \mathbb{R}^{B \times H \times W \times 31 \times 64}
\]

Le module utilise des embeddings positionnels spectraux apprenables et expose également une information positionnelle associée aux longueurs d'onde moyennes des groupes.

**Intérêt :**

Cette méthode permet de comparer une tokenisation spectrale inspirée de SpectralGPT avec le tokenizer de référence.

Les deux produisent 31 tokens par pixel, mais utilisent des mécanismes de projection et de représentation positionnelle différents.

**Limites de l'implémentation :**

Le modèle original utilise notamment des patches spatiaux plus grands et un protocole d'apprentissage spécifique.

Dans notre adaptation :

- Le patch spatial est de taille 1 ;
- Les groupes spectraux sont constitués de 10 bandes ;
- Le préentraînement MAE original n'est pas implémenté ;
- Le module est entraîné avec le pipeline de segmentation.

Il s'agit donc d'une tokenisation inspirée de SpectralGPT, et non d'une reproduction complète du modèle original.

### 4.5. DOFA Dynamic

**Fichier :** `dofa_dynamic.py`

DOFA (*Dynamic One-For-All*) propose une approche dans laquelle les longueurs d'onde sont utilisées explicitement pour construire des représentations adaptées aux différentes modalités de données de télédétection.

L'idée centrale retenue dans notre implémentation est de générer dynamiquement les poids de projection à partir des informations spectrales.

Contrairement aux méthodes précédentes, les longueurs d'onde ne servent pas uniquement à définir des positions ou des groupes : elles participent à la génération des paramètres de convolution.

Le fonctionnement général est le suivant :

1. Les longueurs d'onde sont transformées en représentations sinusoïdales de dimension 128.
2. Ces représentations passent par des couches linéaires avec activation GELU et connexion résiduelle.
3. Elles sont combinées avec des paramètres de requête apprenables.
4. Un Transformer Encoder traite ces informations.
5. Des couches entièrement connectées génèrent les poids et biais nécessaires à la projection spectrale.
6. Les convolutions ainsi générées sont appliquées aux données de réflectance.

Dans notre configuration, les bandes sont réparties en cinq groupes spectraux, selon les mêmes limites que pour SatMAE Group.

La sortie est :

\[
E \in \mathbb{R}^{B \times H \times W \times 5 \times 64}
\]

**Intérêt :**

Cette méthode permet d'étudier une représentation dans laquelle la transformation des données dépend explicitement des longueurs d'onde.

Les paramètres de projection sont générés dynamiquement, plutôt que d'utiliser uniquement des poids fixes associés à chaque groupe de bandes.

**Limites de l'implémentation :**

L'implémentation actuelle constitue une adaptation inspirée de DOFA :

- Le regroupement spectral en cinq groupes a été choisi pour l'intégration avec le L-TAE ;
- Le patch spatial est de taille 1 ;
- Les poids préentraînés des modèles DOFA originaux ne sont pas utilisés ;
- Le nombre de tokens est fixé à cinq dans la configuration groupée utilisée pour les expériences.

Le mode sans regroupement existe également dans le module, mais il produit un seul token spectral par pixel. Il n'est donc pas équivalent à la configuration utilisée dans notre comparaison principale.

---

## 5. Comparaison des dimensions des représentations

Les cinq méthodes utilisent une dimension de caractéristiques \(D=64\), mais ne produisent pas toutes le même nombre de tokens.

| Méthode | Tokens par pixel (S) | Dimension par token (D) | Dimension aplatie (S × D) |
|---|---:|---:|---:|
| Current Tokenizer | 31 | 64 | 1984 |
| PCA Embedding | 30 | 64 | 1920 |
| SatMAE Group | 5 | 64 | 320 |
| SpectralGPT Tokens | 31 | 64 | 1984 |
| DOFA Dynamic | 5 | 64 | 320 |

La dernière colonne correspond à la dimension obtenue lorsque les tokens sont concaténés pour certaines métriques d'évaluation des représentations.

**Attention :** cette dimension aplatie ne correspond ni au nombre de tokens, ni au nombre de bandes spectrales, ni au nombre de composantes PCA.

Par exemple, pour SatMAE Group :

- 5 tokens par pixel ;
- 64 caractéristiques par token ;
- 320 caractéristiques après concaténation.

Le L-TAE ne reçoit pas directement un vecteur aplati de dimension 320 : il reçoit une séquence de cinq tokens de dimension 64.

---

## 6. Évaluation des méthodes

Le fichier `evaluation.py` regroupe plusieurs métriques destinées à analyser les représentations et leur comportement.

### 6.1. Complexité du modèle

- Nombre de paramètres ;
- Taille de la représentation produite ;
- Coût de calcul ;
- Temps d'exécution par batch.

Ces indicateurs permettent de comparer le coût informatique des méthodes.

Il est important de distinguer le nombre total de paramètres du modèle de segmentation et le nombre de paramètres propres à l'embedding.

### 6.2. Qualité des représentations

Le pipeline comprend notamment :

- Linear probe ;
- Silhouette score ;
- CKA ;
- Analyse de la sensibilité au bruit ;
- Réduction de dimension et visualisation avec PCA, t-SNE ou UMAP.

Ces métriques permettent d'étudier les propriétés des représentations sans se limiter aux performances finales de segmentation.

### 6.3. Performance de segmentation

Les expériences utilisent également des métriques de classification et de segmentation, notamment :

- Overall Accuracy (OA) ;
- Mean Intersection over Union (mIoU).

Ces métriques permettent de mesurer les performances du modèle final sur les données de validation et de test.

Les performances dépendent non seulement de l'embedding, mais également du modèle de segmentation, de l'entraînement, de la distribution des classes et de la composition des données.

---

## 7. Validation technique et premiers résultats

Les cinq modules ont été testés sur des données synthétiques à l'aide des tests automatisés. Le résultat obtenu était :

```text
18 passed, 1 skipped, 1 warning
```

Une première validation sur données réelles a également été réalisée sur un seul tile (`TLS_1b`), avec les cinq méthodes.

Cette première expérience avait pour objectif de vérifier que les modules pouvaient être intégrés au pipeline et fonctionner sur de véritables données hyperspectrales.

### 7.1. Limites de cette première expérience

La première validation réelle utilisait :

- Un seul tile ;
- Une seule seed ;
- Une taille de batch de 1 ;
- Jusqu'à 10 époques ;
- Une patience de 3 ;
- Un échantillonnage de 1000 pixels pour certaines métriques d'évaluation.

Des problèmes ont également été observés, notamment des valeurs `NaN` dans la loss de validation et une distribution de classes très différente entre les ensembles d'entraînement, de validation et de test.

Ces résultats ne permettent donc pas de déterminer quelle méthode est la meilleure.

### 7.2. Objectif de l'expérience complète

L'expérience présentée dans la première section du README vise à dépasser ces premières limites en utilisant :

- Les neuf images du dataset ;
- Les cinq méthodes d'embedding ;
- Trois graines aléatoires ;
- Jusqu'à 50 époques d'entraînement.

L'objectif est d'obtenir une comparaison plus représentative et de mieux évaluer la stabilité des résultats.

Il faudra néanmoins continuer à surveiller le comportement de la loss, le traitement des pixels non annotés et la distribution des classes dans les différents splits.

---

## 8. Points importants à retenir

- Les cinq méthodes respectent une interface commune afin de pouvoir être comparées dans le même pipeline.
- Toutes les méthodes ne produisent pas le même nombre de tokens spectraux.
- La dimension des tokens est fixée à 64 dans la configuration étudiée.
- Le L-TAE agrège les tokens pour produire une représentation par pixel.
- Les modules SatMAE, SpectralGPT et DOFA sont des adaptations inspirées des approches originales, sans utilisation de leurs poids préentraînés.
- La PCA est ajustée sur les données d'entraînement et ses paramètres de projection supplémentaires sont appris pendant l'entraînement de la segmentation.
- Les tests automatisés vérifient le fonctionnement technique des modules, mais ne garantissent pas la qualité des résultats scientifiques.
- Les premiers résultats sur TLS_1b constituent une validation exploratoire, et non une comparaison définitive.

## 9. Références théoriques

Les méthodes implémentées s'inspirent des approches suivantes :

- **PCA — Principal Component Analysis :** réduction de dimension statistique par projection sur les directions de variance maximale.
- **SatMAE — Masked Autoencoders for Satellite Image Time Series :** utilisation de représentations de type Transformer et de stratégies d'apprentissage masqué pour les données satellitaires.
- **SpectralGPT :** apprentissage de représentations pour les données hyperspectrales à l'aide de tokens spectraux et d'une architecture de type Transformer.
- **DOFA — Dynamic One-For-All :** génération de représentations dynamiques conditionnées par les informations spectrales et les longueurs d'onde.
- **L-TAE — Lightweight Temporal Attention Encoder :** mécanisme d'attention permettant d'agréger des séquences de représentations.

Pour les détails des architectures originales, il est recommandé de consulter les publications correspondantes. Les descriptions de ce document concernent les adaptations effectivement présentes dans le code de ce projet, et non toutes les fonctionnalités des modèles publiés.
