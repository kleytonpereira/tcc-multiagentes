"""Divide o documento em janelas com sobreposicao, sem perder nenhuma palavra."""
from __future__ import annotations

import re

from ..esquema import Documento, Janela


def dividir_em_janelas(doc: Documento, tamanho: int = 600, sobreposicao: int = 100) -> list[Janela]:
    if not 0 <= sobreposicao < tamanho:
        raise ValueError("a sobreposicao precisa ser menor que o tamanho da janela")
    # guarda a posicao de cada palavra para recortar o texto original, com quebras de linha
    pal = [m.span() for m in re.finditer(r"\S+", doc.texto)]
    janelas: list[Janela] = []
    inicio = 0
    while inicio < len(pal):
        fim = min(inicio + tamanho, len(pal))
        janelas.append(Janela(documento_id=doc.id, indice=len(janelas), inicio=inicio, fim=fim,
                              texto=doc.texto[pal[inicio][0]:pal[fim - 1][1]]))
        if fim == len(pal):
            break
        inicio = fim - sobreposicao
    return janelas
