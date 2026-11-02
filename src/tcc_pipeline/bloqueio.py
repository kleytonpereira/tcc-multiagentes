"""Lista de bloqueio: relatorios que ja estao no corpus e os itens do teste neutro.

Os textos para comparar sao lidos do corpus em memoria, sem copia em disco e sem colunas de voto ou rotulo.
"""
from __future__ import annotations

import json

import pandas as pd

from .corpus import BLOQUEIO, TRADUCAO, carregar_itens, carregar_longos, hash_texto, normalizar, texto_relatorio
from .listas import _marcado, contido, sequencias


class ListaBloqueio:
    def __init__(self, hashes: set[str], textos: list[str]):
        self.hashes = hashes
        self.sequencias = [sequencias(normalizar(t)) for t in textos]

    @classmethod
    def carregar(cls) -> "ListaBloqueio":
        b = json.loads(BLOQUEIO.read_text())
        longos, itens = carregar_longos(), carregar_itens()
        teste = itens.loc[_marcado(itens.teste)]
        pt = pd.read_csv(TRADUCAO, usecols=["rid", "pt"])
        textos = [texto_relatorio(l) for _, l in longos[longos.id.isin(b["ids_bloqueados"])].iterrows()]
        textos += teste.en.dropna().tolist() + pt[pt.rid.isin(teste.rid)].pt.dropna().tolist()
        return cls(set(b["hashes"]), textos)

    def bloqueia(self, texto: str) -> bool:
        """Mesmo texto, texto que contem um item bloqueado, ou trecho de um item bloqueado."""
        if hash_texto(texto) in self.hashes:
            return True
        doc = sequencias(normalizar(texto))
        return any(contido(item, doc) or contido(doc, item) for item in self.sequencias)
