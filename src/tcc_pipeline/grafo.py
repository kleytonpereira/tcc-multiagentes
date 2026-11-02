"""O grafo da pipeline: g1 -> extrator -> g2 -> analista -> g3 -> consolidador -> g4.

Cada no e uma funcao que recebe o estado e devolve as chaves que mudou. Os nos reais entram por
`Nos`; os que ainda nao existem apenas passam o estado adiante.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from langgraph.graph import END, START, StateGraph

from .esquema import EstadoPipeline

No = Callable[[EstadoPipeline], dict]
ORDEM = ("g1", "extrator", "g2", "analista", "g3", "consolidador", "g4")


def _passa(_: EstadoPipeline) -> dict:
    return {}


@dataclass
class Nos:
    g1: No = _passa
    extrator: No = _passa
    g2: No = _passa
    analista: No = _passa
    g3: No = _passa
    consolidador: No = _passa
    g4: No = _passa


def _depois_do_g1(estado: EstadoPipeline) -> str:
    return END if estado.get("recusado") else "extrator"


def construir_grafo(nos: Nos | None = None, rastreador=None):
    nos = nos or Nos()
    g = StateGraph(EstadoPipeline)
    for nome in ORDEM:
        no = getattr(nos, nome)
        g.add_node(nome, rastreador.envolver(nome, no) if rastreador else no)
    g.add_edge(START, "g1")
    g.add_conditional_edges("g1", _depois_do_g1, ["extrator", END])
    for a, b in zip(ORDEM[1:], ORDEM[2:]):
        g.add_edge(a, b)
    g.add_edge("g4", END)
    return g.compile()
