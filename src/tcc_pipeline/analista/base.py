"""Contrato de todo motor do analista. O no so conhece isto, entao ML e LLM se trocam sem mudar o grafo."""
from __future__ import annotations

from typing import Protocol

import numpy as np
from pydantic import BaseModel

from ..esquema import RiscoExtraido

CLASSES = ["Product Engineering", "Development Environment", "Program Constraints"]


class Predicao(BaseModel):
    classe: str
    probabilidades: dict[str, float]
    confianca: float
    motor: str
    versao: str


class RiscoAnalisado(RiscoExtraido):
    classe: str
    probabilidades: dict[str, float]
    confianca: float
    motor: str
    versao: str
    elemento: str | None = None   # os 13 elementos ficam para uma versao futura
    revisao: bool = False
    motivos_revisao: list[str] = []


class Motor(Protocol):
    nome: str
    versao: str
    limiar: float | None

    def classificar(self, textos: list[str]) -> list[Predicao]: ...


def predicoes(P: np.ndarray, nome: str, versao: str) -> list[Predicao]:
    """Matriz n x 3, na ordem de CLASSES, vira a lista de predicoes."""
    return [Predicao(classe=CLASSES[int(p.argmax())], probabilidades={c: float(x) for c, x in zip(CLASSES, p)},
                     confianca=float(p.max()), motor=nome, versao=versao) for p in np.asarray(P, dtype=float)]
