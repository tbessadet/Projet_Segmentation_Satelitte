from torch import nn
import torch
import math

## Partir de (Batch, Canal=310) -> Tout les pixels sont traités indépendament
    # Faire des groupes dans les canaux = 31 Groupes (série spectrale) de 10 Bandes -> (B, G, L)
    # On ne fais pas transformer classique : chaque tête vois l'ensemble des valeurs (les G*L valeurs), mais q paramètre et v = entrée
    # Attention : après N tête -> (B, G, L, N)
    # MLP : (B, G, L)
    # PUIS on boucle dans l layer identique (rajouter des skip, des norm ... à tester)

def band_split(x, L: int): # (B, C)
    '''
    (Batch, Canal) -> (Batch, Groupe, Largeur) : on sépare les canaux en G groupes de L bandes
    bandes = int : la taille des bandes
    '''
    B, C = x.size() #print
    if C % L != 0:
        raise ValueError(f"découpage incomplet {C/L} bandes par groupe")
    return x.view(B, -1, L) # (B, G, L)


class PosEncoder(nn.Module):
    # ------------------------------------------------------------------------------------------
    # [MODIF GLEISON]
    
    # Fourier features de la lambda NORMALISÉE dans [0, 1] (Tancik et al. 2020) :
    #   gamma(lambda) = [sin(2 pi b_j lambda), cos(2 pi b_j lambda)], 16 fréquences b_j ~ N(0, 3^2)
    #   tirées une fois (fixes, graine 0), puis une couche linéaire apprise 32 -> L.
    #   Groupes proches en lambda -> vecteurs proches ; groupes lointains -> vecteurs différents.
    #   C'est la position qui a donné les meilleurs résultats dans nos tests (Fourier-lambda).
    # ------------------------------------------------------------------------------------------
    def __init__(self, L: int, n_frec: int = 16, sigma: float = 3.0, graine: int = 0):
        super().__init__()
        self.L = L
        g = torch.Generator().manual_seed(graine)
        self.register_buffer("b", torch.randn(n_frec, generator=g) * sigma)  # fréquences fixes
        self.proj = nn.Linear(2 * n_frec, L)                                # projection apprise -> L

    def forward(self, pos):
        # pos : (G,) longueur d'onde moyenne de chaque groupe en nm -> sortie (G, L)
        lam = pos.float()
        lam = (lam - lam.min()) / (lam.max() - lam.min())                     # normalisation dans [0, 1]
        ang = 2 * math.pi * lam.unsqueeze(-1) * self.b                        # (G, n_frec)
        return self.proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)) # (G, L)


class LTAE(nn.Module):
    def __init__(self, L:int, n_head=16, dropout=0.0, first=False):
        super().__init__()

        # hyper-paramètres :
        self.L = L
        self.n_head = n_head

        # couches :
        self.norm_in = nn.LayerNorm(L)
        self.Q = nn.Parameter(torch.randn(n_head, L) * math.sqrt(2.0 / L)) # Paramètres requête appris initialisé aléatoires
        self.fc_k = nn.Linear(L, n_head * L)
        self.drop = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(L)
        self.first = first
        self.pos_enc = PosEncoder(L)

    def forward(self, x, pos):
        if self.first:
            x = band_split(x, self.L) + self.pos_enc(pos)
        
        B, G, L = x.shape   # (B, G, L)
        if self.L != L:
            raise ValueError(f"hyper-paramètres mal entré : dim L de x {L} différent du self.L {self.L}")        

        x = self.norm_in(x)                                             # h: (B, G, L)
        k = self.fc_k(x).view(B, G, self.n_head, L)                     # k: (B, G, n_head, L)
        score = torch.einsum('hl,bghl->bhg', self.Q, k) / math.sqrt(L)  # score: (B, n_head, G)
            # h : n_head
            # l : L
            # b : batch
            # g : G - les groupes
        attn = self.drop(score.softmax(-1)) # softmax sur les groupes 
        out = torch.einsum('bhg,bgl->bhl', attn, x)                     # out: (B, n_head, L)
        return self.norm_out(out).flatten(1)                            # out: (B, n_head, L)


class MLP(nn.Module):
    def __init__(self, n_head, n_in, logits=None):
        super().__init__()
        self.n_head = n_head
        self.logits = logits

        if logits is None:
            self.seq = nn.Sequential(nn.Linear(n_in,128), nn.BatchNorm1d(128), nn.ReLU(), 
                                     nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), 
                                     nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(),
                                    nn.Linear(512, n_in))
            self.norm_out = nn.LayerNorm(n_in)
        else:
            self.seq = nn.Sequential(nn.Linear(n_in,128), nn.BatchNorm1d(128), nn.ReLU(), 
                                     nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), 
                                     nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(), 
                                     nn.Linear(512, logits))

    def forward(self, x):
        B, _ = x.size()   # (B, n_in = n_head * L)

        if self.logits is None:
            out = self.seq(x) + x                                   # passe MLP + skip connexion (B, n_in)
            return self.norm_out(out).reshape(B, self.n_head, -1)      # Normalisation de en sortie (B, n_head, L)
        else:
            return self.seq(x)


class Block(nn.Module):
    def __init__(self, ltae, mlp):
        super().__init__()
        self.ltae = ltae
        self.mlp = mlp

    def forward(self, x, pos):
        return self.mlp(self.ltae(x, pos))


class LTAE_encoder(nn.Module):
    def __init__(self, layer, classes: int, L:int, n_head=16, dropout=0.0):
        '''
                Attention puis MLP
        (B, G, L) -> (B, N, L) -> (B, N, L) ... -> ()
        '''
        super().__init__()
        self.layer = layer
        self.L = L
        self.n_head = n_head
        self.dropout = dropout

        if layer < 0:
            raise ValueError(f"nombre de layer intermediaire {layer} attendus >= 0")

        n_in = self.n_head * self.L
        self.layers = nn.ModuleDict()
        self.layers["layer_in"] = Block(LTAE(self.L, self.n_head, self.dropout, True), 
                                        MLP(self.n_head, n_in))
        for k in range(1, layer+1):  # Nombre de layer intermediaire
            self.layers[f"layer_{k}"] = Block(LTAE(self.L, self.n_head, self.dropout), 
                                              MLP(self.n_head, n_in))
        self.layers["layer_out"] = LTAE(self.L, self.n_head, self.dropout)
        self.classif = MLP(self.n_head, n_in, logits=classes)

    def forward(self, x, pos):
        for name in self.layers:
            x = self.layers[name](x, pos)
        return x                                   # sorti du modèle (B, n_head*L)

    def classify(self, x):
        return self.classif(x)  # logits (B, classes)