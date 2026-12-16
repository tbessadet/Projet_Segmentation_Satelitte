from torch import nn

## Partir de (Batch, Canal=310) -> Tout les pixels sont traités indépendament
    # Faire des groupes dans les canaux = 31 Groupes (série spectrale) de 10 Bandes -> (B, G, B)
    # On ne fais pas transformer classique : chaque tête vois l'ensemble des valeurs (les G*B valeurs), mais q paramètre et v = entrée
    # Attention : après N tête -> (B, G, B, N)
    # MLP : (B, G, B)
    # PUIS on boucle dans l layer identique (rajouter des skip, des norm ... à tester)


class LTAE(nn.module):
    def __init__(self, n_emb:int, n_head=16, dropout=0.2, ):
        '''
        
        '''
    
    def band_split(x, L: int): # (B, C)
        '''
        (Batch, Canal) -> (Batch, Groupe, Largeur) : on sépare les canaux en G groupes de L bandes
        bandes = int : la taille des bandes
        '''
        B, C = x.size()
        if C % L != 0:
            raise ValueError(f"découpage incomplet {C/L} bandes par groupe")
        return x.view(B, -1, L) # (B, G, L)