"""Separa os relatorios longos em limpos (avaliaveis) e bloqueados.

Bloqueado e todo relatorio que ja aparece no corpus traduzido, por id ou por texto quase igual:
pode estar no treino do analista ou no teste neutro, e o aluno ainda pode rotular esses itens.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .corpus import hash_texto, normalizar, texto_relatorio

PREFIXO = 80
MIN_PALAVRAS_ITEM = 30
TAM_SEQUENCIA = 5
LIMIAR_CONTIDO = 0.8


def sequencias(texto_normalizado: str) -> set[tuple[str, ...]]:
    p = texto_normalizado.split()
    return {tuple(p[i:i + TAM_SEQUENCIA]) for i in range(max(len(p) - TAM_SEQUENCIA + 1, 1))}


def contido(item: set, documento: set) -> bool:
    """Boa parte das sequencias de 5 palavras do item aparece no documento."""
    return len(item & documento) / max(len(item), 1) >= LIMIAR_CONTIDO


@dataclass
class Separacao:
    limpos: list[str]
    bloqueados: list[str]
    repetidos: list[str]
    por_id: int
    por_texto: int


def _rids_por_prefixo(mapa: pd.DataFrame) -> dict[str, set[str]]:
    indice: dict[str, set[str]] = {}
    for rid, texto in zip(mapa.rid, mapa.texto):
        indice.setdefault(normalizar(texto)[:PREFIXO], set()).add(rid)
    return indice


def _rids_do_relatorio(linha, indice: dict[str, set[str]]) -> set[str]:
    """O mapa guarda titulo + licao (ou outra combinacao): tenta cada uma e une o que achar."""
    titulo = normalizar(linha.get("titulo", ""))
    achados: set[str] = set()
    for corpo in ("licao", "evento"):
        for candidato in (f"{titulo} {normalizar(linha.get(corpo, ''))}", normalizar(linha.get(corpo, ""))):
            achados |= indice.get(candidato[:PREFIXO], set())
    return achados or indice.get(titulo[:PREFIXO], set())


def separar(longos: pd.DataFrame, mapa: pd.DataFrame, itens: pd.DataFrame) -> Separacao:
    indice = _rids_por_prefixo(mapa)
    no_corpus = set(itens.rid)
    llis = [normalizar(t) for t in itens.loc[itens.fonte == "llis", "en"]]
    llis = [sequencias(t) for t in llis if len(t.split()) >= MIN_PALAVRAS_ITEM]

    limpos, bloqueados, repetidos, por_id, por_texto = [], [], [], 0, 0
    vistos: set[str] = set()
    for _, linha in longos.iterrows():
        texto = texto_relatorio(linha)
        h = hash_texto(texto)
        if _rids_do_relatorio(linha, indice) & no_corpus:
            bloqueados.append(linha["id"]); por_id += 1
            continue
        seq = sequencias(normalizar(texto))
        if any(contido(item, seq) for item in llis):
            bloqueados.append(linha["id"]); por_texto += 1
            continue
        if h in vistos:
            repetidos.append(linha["id"])
            continue
        vistos.add(h)
        limpos.append(linha["id"])
    return Separacao(limpos, bloqueados, repetidos, por_id, por_texto)


def hashes_bloqueados(longos: pd.DataFrame, itens: pd.DataFrame, bloqueados: list[str]) -> list[str]:
    """Hashes dos relatorios bloqueados e de todos os itens do teste neutro. Nunca o texto."""
    fora = longos[longos.id.isin(bloqueados)]
    h = {hash_texto(texto_relatorio(l)) for _, l in fora.iterrows()}
    h |= {hash_texto(t) for t in itens.loc[_marcado(itens.teste), "en"]}
    return sorted(h)


def _marcado(coluna: pd.Series) -> pd.Series:
    return coluna.astype(str).str.lower().isin(["1", "1.0", "true"])
