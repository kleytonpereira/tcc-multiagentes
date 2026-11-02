"""Verificacao de sustentacao: o trecho sustenta o enunciado? O G2 so garante que o trecho existe no documento.

Fica desligada por padrao e so marca para revisao, nunca descarta. Vale so se a auditoria mostrar ganho.
O limiar de contradicao e decisao original, e o enunciado e hipotetico ("X pode acontecer"), diferente do treino do modelo.
"""
from __future__ import annotations

from typing import Protocol

MODELO_NLI = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
LIMIAR_CONTRADICAO = 0.5


class Verificador(Protocol):
    def pontuar(self, pares: list[tuple[str, str]]) -> list[dict[str, float]]: ...


class VerificadorNLI:
    """Roda na CPU, para nunca disputar a GPU com o LLM."""

    def __init__(self, modelo: str = MODELO_NLI, lote: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.lote = torch, lote
        self.tok = AutoTokenizer.from_pretrained(modelo)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(modelo).eval()
        self.rotulos = {i: r.lower() for i, r in self.modelo.config.id2label.items()}

    def pontuar(self, pares: list[tuple[str, str]]) -> list[dict[str, float]]:
        out = []
        for i in range(0, len(pares), self.lote):
            trechos, enunciados = zip(*pares[i:i + self.lote])
            x = self.tok(list(trechos), list(enunciados), truncation=True, max_length=256, padding=True, return_tensors="pt")
            with self.torch.no_grad():
                p = self.torch.softmax(self.modelo(**x).logits, -1)
            out += [{self.rotulos[j]: float(v) for j, v in enumerate(l)} for l in p]
        return out


def fraca(pontos: dict[str, float], limiar: float = LIMIAR_CONTRADICAO) -> bool:
    return pontos.get("contradiction", 0.0) >= limiar
