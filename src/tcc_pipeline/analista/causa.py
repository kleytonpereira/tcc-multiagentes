"""Classificar pela causa: o SEI classifica pela origem do risco, e a consequencia ("atrasar o prazo") desvia o classificador."""
from __future__ import annotations

import re

_MOLDE = re.compile(r"^\s*(?:because of|due to|por causa d[eao]s?|devido [aà]o?s?|em raz[aã]o d[eao]s?)\s+(?P<causa>.+?),\s+\S", re.IGNORECASE | re.DOTALL)
MIN_PALAVRAS = 2


def parte_causa(enunciado: str) -> str:
    """Devolve so a causa de "Por causa de X, Y pode acontecer". Sem o molde, devolve o texto inteiro."""
    m = _MOLDE.match(enunciado)
    if m and len(m.group("causa").split()) >= MIN_PALAVRAS:
        return m.group("causa").strip()
    return enunciado


class MotorSoCausa:
    """Envolve qualquer motor: ele so recebe a causa de cada enunciado."""

    def __init__(self, motor):
        self.motor, self.nome, self.limiar = motor, f"{motor.nome}+causa", motor.limiar
        self.versao = f"{motor.versao}+causa"

    def classificar(self, textos):
        return self.motor.classificar([parte_causa(t) for t in textos])
