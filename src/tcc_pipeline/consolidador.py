"""No consolidador: junta o que e quase igual, marca o que so parece igual e organiza por classe. Nao usa LLM."""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Callable

import numpy as np

from .analista.base import CLASSES, RiscoAnalisado
from .analista.embeddings import E5, embeddings
from .corpus import normalizar
from .esquema import EstadoPipeline, EventoGuardrail


class RiscoFinal(RiscoAnalisado):
    id: str
    fundidos: int = 1                # quantos riscos originais viraram este
    possiveis_duplicatas: list[str] = []


def _grupos(textos: list[str], limiar: float) -> list[list[int]]:
    """Junta por texto parecido. Se A parece com B e B com C, os tres ficam juntos."""
    pai = list(range(len(textos)))

    def raiz(i: int) -> int:
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i
    norm = [normalizar(t) for t in textos]
    for i in range(len(norm)):
        for j in range(i + 1, len(norm)):
            if SequenceMatcher(None, norm[i], norm[j]).ratio() >= limiar:
                pai[raiz(j)] = raiz(i)
    grupos: dict[int, list[int]] = {}
    for i in range(len(norm)):
        grupos.setdefault(raiz(i), []).append(i)
    return list(grupos.values())


def _fundir(membros: list[RiscoAnalisado]) -> RiscoFinal:
    """O texto e o do primeiro; a classe, a do mais confiante; a confianca, a menor: o item herda a duvida."""
    primeiro, certo = membros[0], max(membros, key=lambda r: r.confianca)
    motivos = list(dict.fromkeys(m for r in membros for m in r.motivos_revisao))
    if len({r.classe for r in membros}) > 1:
        motivos.append("conflito_de_classe")
    return RiscoFinal(id="", enunciado=primeiro.enunciado, ancora_id=primeiro.ancora_id,
                      trechos=list(dict.fromkeys(t for r in membros for t in r.trechos)),
                      janelas=sorted({j for r in membros for j in r.janelas}),
                      classe=certo.classe, probabilidades=certo.probabilidades, confianca=min(r.confianca for r in membros),
                      motor=primeiro.motor, versao=primeiro.versao, revisao=bool(motivos), motivos_revisao=motivos,
                      fundidos=len(membros))


def _e5(textos: list[str]) -> np.ndarray:
    return embeddings(E5, textos)


def consolidar(riscos: list[RiscoAnalisado], limiar_texto: float, limiar_sentido: float,
               embutir: Callable[[list[str]], np.ndarray] = _e5) -> tuple[list[RiscoFinal], list[EventoGuardrail]]:
    finais = [_fundir([riscos[i] for i in g]) for g in _grupos([r.enunciado for r in riscos], limiar_texto)]
    finais.sort(key=lambda r: (CLASSES.index(r.classe), r.janelas[0] if r.janelas else 0))
    for n, r in enumerate(finais, 1):
        r.id = f"R{n:03d}"

    eventos = []
    if absorvidos := len(riscos) - len(finais):
        eventos.append(EventoGuardrail(ponto="G4", regra="riscos_fundidos", acao="marcou", contagem=absorvidos))
    eventos += [EventoGuardrail(ponto="G4", regra="conflito_de_classe", acao="marcou", detalhe=r.id)
                for r in finais if "conflito_de_classe" in r.motivos_revisao]
    if len(finais) > 1 and limiar_sentido <= 1:
        # compara os trechos, nao os enunciados: no piloto, enunciados do mesmo relatorio em portugues ficaram quase todos
        # acima de 0,95 e nao separavam nada. O trecho fica no idioma do documento, entao o limiar vale nos dois caminhos.
        E = embutir([" ".join(r.trechos) for r in finais])
        S = E @ E.T
        for i in range(len(finais)):
            for j in range(i + 1, len(finais)):
                if S[i, j] >= limiar_sentido:
                    finais[i].possiveis_duplicatas.append(finais[j].id)
                    finais[j].possiveis_duplicatas.append(finais[i].id)
                    eventos.append(EventoGuardrail(ponto="G4", regra="possivel_duplicata", acao="marcou", detalhe=f"{finais[i].id} e {finais[j].id}"))
    for r in finais:
        if r.possiveis_duplicatas:
            r.revisao = True
            r.motivos_revisao = [*r.motivos_revisao, "possivel_duplicata"]
    return finais, eventos


SEM_CONSOLIDAR = dict(limiar_texto=1.01, limiar_sentido=2.0)   # C0 e C1: so da id e organiza, sem juntar nem marcar


def no_consolidador(limiar_texto: float, limiar_sentido: float, embutir: Callable[[list[str]], np.ndarray] = _e5):
    def no(estado: EstadoPipeline) -> dict:
        finais, eventos = consolidar(estado.get("riscos_analisados", []), limiar_texto, limiar_sentido, embutir)
        return {"riscos_finais": finais, "eventos": estado.get("eventos", []) + eventos}
    return no
