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
    B, C = x.size()
    if C % L != 0:
        raise ValueError(f"découpage incomplet {C/L} bandes par groupe")
    return x.view(B, -1, L) # (B, G, L)

class LTAE(nn.Module):
    def __init__(self, L:int, n_head=16, dropout=0.0):
        super().__init__()
        '''
                Attention puis MLP
        (B, G, L) -> (B, L, N) -> (B, L, N) /ou/ (B, L)
        '''

        # hyper-paramètres :
        self.L = L
        self.n_head = n_head

        # couches :
        self.norm_in = nn.LayerNorm(L)
        self.Q = nn.Parameter(torch.randn(n_head, L) * math.sqrt(2.0 / L)) # Paramètres requête appris initialisé aléatoires
        self.fc_k = nn.Linear(L, n_head * L)
        self.drop = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(L)

    def pos_enc(self, pos):
        return pos

    def forward(self, x, pos):
        x = band_split(x, self.L)

        B, G, L = x.shape   # (B, G, L)
        if self.L != L:
            raise ValueError(f"hyper-paramètres mal entré : dim L de x {L} différent du self.L {self.L}")        

        x = self.norm_in(x) + self.pos_enc(pos)                         # h: (B, G, L)
        k = self.fc_k(x).view(B, G, self.n_head, L)                     # k: (B, G, n_head, L)
        score = torch.einsum('hl,bghl->bhg', self.Q, k) / math.sqrt(L)  # score: (B, n_head, G)
            # h : n_head
            # l : L
            # b : batch
            # g : G - les groupes
        attn = self.drop(score.softmax(-1)) # softmax sur les groupes 
        out = torch.einsum('bhg,bgl->bhl', attn, x)                     # out: (B, n_head, L)
        out = self.norm_out(out)
        return out.flatten(1)                                           # out: (B, n_head*L)

class MLP(nn.Module):
    def __init__(self, l:int):
        super().__init__()
