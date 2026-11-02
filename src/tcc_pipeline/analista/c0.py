"""Baseline C0: a classe ja vem do extrator. Nao ha probabilidade: 1,0 aqui e so o formato, nao uma confianca medida."""
from __future__ import annotations

from ..esquema import EstadoPipeline, RiscoExtraido
from .base import CLASSES, Predicao

NOME = "c0"


def predicoes_c0(riscos: list[RiscoExtraido], versao: str) -> list[Predicao]:
    return [Predicao(classe=r.classe_c0, probabilidades={c: float(c == r.classe_c0) for c in CLASSES}, confianca=1.0, motor=NOME, versao=versao)
            for r in riscos]


def no_analista_c0(versao: str, perfil=None):
    def no(estado: EstadoPipeline) -> dict:
        riscos = estado.get("riscos_extraidos", [])
        textos = [r.enunciado for r in riscos]
        return {"predicoes": predicoes_c0(riscos, versao), "fora_do_perfil": perfil.fora(textos) if perfil else [False] * len(textos),
                "limiar_motor": None}
    return no
