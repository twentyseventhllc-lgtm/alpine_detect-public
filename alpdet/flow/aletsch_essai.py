"""Un tirage d'erreur sur le cas de l'Aletsch (pour incertain.py)."""
from . import aletsch_suivi as S
from .incertain import devie


def un(g): r = S.remonte(devie(S.champ("retenu"), g)); return dict(graine=g, **S.resume(r))
