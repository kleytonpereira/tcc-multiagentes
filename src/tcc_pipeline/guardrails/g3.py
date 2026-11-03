"""G3: a saida do motor e valida? Em quais itens uma pessoa precisa olhar?"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..analista.base import CLASSES, Motor, Predicao, RiscoAnalisado
from ..analista.embeddings import E5, embeddings
from ..esquema import EstadoPipeline, EventoGuardrail, RiscoExtraido


class ErroGuardrail(RuntimeError):
    """Algo que nunca deveria acontecer: a execucao para, em vez de gravar um resultado errado."""


class Perfil:
    """Quao parecido um enunciado e com o treino. Muito diferente: o classificador esta fora do que conhece.

    Cada idioma tem o seu encoder: em portugues, o e5 deixa quase tudo parecido e nao separa nada.
    """

    def __init__(self, E: np.ndarray, limite: float, encoder: str = E5):
        self.E, self.limite, self.encoder = E, limite, encoder

    @classmethod
    def carregar(cls, arquivo: Path) -> "Perfil":
        d = np.load(arquivo)
        return cls(d["E"], float(d["limite"]), str(d["encoder"]))

    def fora(self, textos: list[str]) -> list[bool]:
        if not textos:
            return []
        return ((embeddings(self.encoder, textos) @ self.E.T).max(1) < self.limite).tolist()


def validar(p: Predicao) -> None:
    soma = sum(p.probabilidades.values())
    if p.classe not in CLASSES or set(p.probabilidades) != set(CLASSES) or abs(soma - 1) > 1e-6:
        raise ErroGuardrail(f"saida invalida do motor {p.motor}: classe {p.classe}, soma {soma}")


def g3_verificar(riscos: list[RiscoExtraido], preds: list[Predicao], limiar: float | None,
                 fora: list[bool]) -> tuple[list[RiscoAnalisado], list[EventoGuardrail]]:
    if len(riscos) != len(preds):
        raise ErroGuardrail(f"{len(riscos)} riscos e {len(preds)} predicoes")
    saida, eventos = [], []
    for r, p, f in zip(riscos, preds, fora):
        validar(p)
        motivos = []
        if limiar is None:
            motivos.append("motor_sem_limiar")
        elif p.confianca < limiar:
            motivos.append("confianca_baixa")
        if f:
            motivos.append("fora_do_perfil")
        if r.sustentacao_fraca:
            motivos.append("sustentacao_fraca")
        saida.append(RiscoAnalisado(**r.model_dump(), **p.model_dump(), revisao=bool(motivos), motivos_revisao=motivos))
        # a sustentacao ja virou evento no G2, onde foi medida
        eventos += [EventoGuardrail(ponto="G3", regra=m, acao="marcou") for m in motivos if m != "sustentacao_fraca"]
    return saida, eventos


def no_analista(motor: Motor, perfil: Perfil | None = None):
    """Classifica e ja passa pelo G3. Os dois nos do grafo dividem o trabalho sem recalcular nada."""
    def no(estado: EstadoPipeline) -> dict:
        riscos = estado.get("riscos_extraidos", [])
        textos = [r.enunciado for r in riscos]
        return {"predicoes": motor.classificar(textos), "fora_do_perfil": perfil.fora(textos) if perfil else [False] * len(textos),
                "limiar_motor": motor.limiar}
    return no


def no_g3(estado: EstadoPipeline) -> dict:
    analisados, eventos = g3_verificar(estado.get("riscos_extraidos", []), estado.get("predicoes", []),
                                       estado.get("limiar_motor"), estado.get("fora_do_perfil", []))
    return {"riscos_analisados": analisados, "eventos": estado.get("eventos", []) + eventos}
