"""G2: o que o extrator devolveu tem formato valido e esta comprovado no documento?"""
from __future__ import annotations

from pydantic import BaseModel, ValidationError
from rapidfuzz import fuzz

from ..corpus import normalizar
from ..esquema import EstadoPipeline, EventoGuardrail, Janela, RiscoExtraido
from ..extrator.prompt import SaidaLLM
from .sustentacao import fraca

MIN_PALAVRAS_TRECHO = 4


def ler_saida(texto_llm: str, modelo: type[BaseModel] = SaidaLLM) -> BaseModel | None:
    """None quando a resposta nao e JSON valido, por exemplo cortada pelo limite de tokens."""
    try:
        return modelo.model_validate_json(texto_llm)
    except ValidationError:
        return None


def trecho_encontrado(trecho: str, texto: str, limiar: int = 90) -> bool:
    t = normalizar(trecho)
    if len(t.split()) < MIN_PALAVRAS_TRECHO:
        return False   # poucas palavras aparecem em qualquer texto e nao comprovam nada
    return fuzz.partial_ratio(t, normalizar(texto)) >= limiar


def g2_verificar(riscos: list[RiscoExtraido], janelas: list[Janela], ids_ancora: set[str],
                 limiar: int = 90) -> tuple[list[RiscoExtraido], list[EventoGuardrail]]:
    por_indice = {j.indice: j.texto for j in janelas}
    aprovados, eventos = [], []
    for r in riscos:
        origem = " ".join(por_indice[i] for i in r.janelas)
        if not r.enunciado.strip():
            eventos.append(EventoGuardrail(ponto="G2", regra="enunciado_vazio", acao="descartou"))
            continue
        if not all(trecho_encontrado(t, origem, limiar) for t in r.trechos) or not r.trechos:
            eventos.append(EventoGuardrail(ponto="G2", regra="trecho_nao_encontrado", acao="descartou", detalhe=r.enunciado))
            continue
        if r.ancora_id is not None and r.ancora_id not in ids_ancora:
            eventos.append(EventoGuardrail(ponto="G2", regra="ancora_inexistente", acao="limpou", detalhe=str(r.ancora_id)))
            r = r.model_copy(update={"ancora_id": None})
        aprovados.append(r)
    return aprovados, eventos


def no_g2(limiar: int, ids_ancora: set[str], verificador=None):
    def no(estado: EstadoPipeline) -> dict:
        aprovados, eventos = g2_verificar(estado.get("riscos_brutos", []), estado.get("janelas", []), ids_ancora, limiar)
        if verificador is not None and aprovados:
            pontos = verificador.pontuar([(" ".join(r.trechos), r.enunciado) for r in aprovados])
            aprovados = [r.model_copy(update={"sustentacao": p, "sustentacao_fraca": fraca(p)}) for r, p in zip(aprovados, pontos)]
            eventos += [EventoGuardrail(ponto="G2", regra="sustentacao_fraca", acao="marcou") for r in aprovados if r.sustentacao_fraca]
        return {"riscos_extraidos": aprovados, "eventos": estado.get("eventos", []) + eventos}
    return no
