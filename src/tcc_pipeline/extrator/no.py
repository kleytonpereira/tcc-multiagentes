"""No extrator: passa cada janela pelo LLM e guarda tudo o que foi enviado e recebido."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel

from ..analista.base import CLASSES
from ..config import Config
from ..esquema import Documento, EstadoPipeline, EventoGuardrail, Janela, RegistroLLM, RiscoExtraido
from ..guardrails.g2 import ler_saida
from .janelas import dividir_em_janelas
from .llm import ClienteLLM, TempoEsgotado
from .prompt import PIPELINE, Ancora, Modo

TEMPERATURA_NOVA_TENTATIVA = 0.3
MARGEM_CONTEXTO = 64


class ResultadoExtracao(BaseModel):
    janelas: list[Janela]
    riscos: list[RiscoExtraido]
    eventos: list[EventoGuardrail]
    registros: list[RegistroLLM]


def _opcoes(cfg: Config, tentativa: int, tokens_entrada: int = 0) -> dict:
    """Com temperatura 0 e a mesma seed, repetir daria a mesma resposta: a nova tentativa precisa mudar algo.

    A nova tentativa usa todo o contexto que sobra, porque a causa mais comum de JSON invalido e a resposta cortada.
    """
    e = cfg.extrator
    if tentativa == 0:
        return dict(temperature=e.temperatura, seed=e.seed, num_ctx=e.num_ctx, num_predict=e.num_predict)
    return dict(temperature=TEMPERATURA_NOVA_TENTATIVA, seed=e.seed + tentativa, num_ctx=e.num_ctx,
                num_predict=max(e.num_predict, e.num_ctx - tokens_entrada - MARGEM_CONTEXTO))


LETRA_CLASSE = dict(zip("ABC", CLASSES))


def _risco(item, indice: int, modo: Modo) -> RiscoExtraido:
    classe = getattr(item, "classe", None)
    return RiscoExtraido(enunciado=item.enunciado, trechos=[modo.limpar_trecho(item.trecho)], janelas=[indice], ancora_id=item.ancora_id,
                         classe_c0=LETRA_CLASSE[classe] if classe else None)


def _extrair_janela(j: Janela, idioma: str, ancoras: list[Ancora] | None, cfg: Config, cliente: ClienteLLM, modo: Modo):
    sistema, usuario = modo.montar(j, idioma, ancoras)
    esquema = modo.saida.model_json_schema()
    registros, eventos = [], []
    tokens_entrada, esgotou = 0, False
    for tentativa in range(cfg.extrator.novas_tentativas + 1):
        try:
            r = cliente.gerar_json(sistema, usuario, esquema, _opcoes(cfg, tentativa, tokens_entrada))
        except TempoEsgotado:
            eventos.append(EventoGuardrail(ponto="G2", regra="tempo_esgotado", acao="marcou", detalhe=f"janela {j.indice}, tentativa {tentativa}"))
            esgotou = True
            continue
        esgotou = False
        tokens_entrada = r.tokens_entrada
        registros.append(RegistroLLM(janela=j.indice, tentativa=tentativa, sistema=sistema, usuario=usuario, resposta=r.texto,
                                     modelo=r.modelo, digest=r.digest, opcoes=r.opcoes, duracao_s=r.duracao_s,
                                     tokens_entrada=r.tokens_entrada, tokens_saida=r.tokens_saida))
        if r.tokens_entrada + r.opcoes.get("num_predict", 0) > cfg.extrator.num_ctx:
            eventos.append(EventoGuardrail(ponto="G2", regra="contexto_no_limite", acao="marcou", detalhe=f"janela {j.indice}"))
        saida = ler_saida(r.texto, modo.saida)
        if saida is not None and not saida.trata_de_software:
            eventos.append(EventoGuardrail(ponto="G2", regra="janela_fora_de_escopo", acao="descartou", detalhe=f"janela {j.indice}",
                                           contagem=max(len(saida.riscos), 1)))
            return [], eventos, registros
        if saida is not None:
            return [_risco(i, j.indice, modo) for i in saida.riscos], eventos, registros
        eventos.append(EventoGuardrail(ponto="G2", regra="json_invalido", acao="marcou", detalhe=f"janela {j.indice}, tentativa {tentativa}"))
    regra = "tempo_esgotado_final" if esgotou else "json_invalido_final"
    eventos.append(EventoGuardrail(ponto="G2", regra=regra, acao="descartou", detalhe=f"janela {j.indice}"))
    return [], eventos, registros


def _chave(doc: Documento, idioma: str, ancoras, cfg: Config, digest: str, modo: Modo) -> str:
    # o prompt entra na chave: mudou o texto do prompt, a extracao guardada deixa de valer
    sistema, _ = modo.montar(Janela(documento_id="", indice=0, inicio=0, fim=0, texto=""), idioma, ancoras)
    bruto = json.dumps([doc.texto, idioma, sistema, modo.saida.model_json_schema(), cfg.extrator.model_dump(), digest], sort_keys=True)
    return hashlib.sha256(bruto.encode()).hexdigest()[:24]


def extrair_documento(doc: Documento, idioma: str, ancoras: list[Ancora] | None, cfg: Config, cliente: ClienteLLM,
                      cache: Path | None = None, modo: Modo = PIPELINE) -> ResultadoExtracao:
    arq = cache / f"{_chave(doc, idioma, ancoras, cfg, getattr(cliente, 'digest', ''), modo)}.json" if cache else None
    if arq and arq.exists():
        return ResultadoExtracao.model_validate_json(arq.read_text())
    e = cfg.extrator
    janelas = dividir_em_janelas(doc, e.janela_palavras, e.sobreposicao_palavras)
    riscos, eventos, registros = [], [], []
    for j in janelas:
        ri, ev, re_ = _extrair_janela(j, idioma, ancoras, cfg, cliente, modo)
        riscos += ri; eventos += ev; registros += re_
    res = ResultadoExtracao(janelas=janelas, riscos=riscos, eventos=eventos, registros=registros)
    if arq:
        arq.parent.mkdir(parents=True, exist_ok=True)
        arq.write_text(res.model_dump_json())
    return res


def no_extrator(cfg: Config, cliente: ClienteLLM, ancoras: list[Ancora] | None, cache: Path | None = None, modo: Modo = PIPELINE):
    def no(estado: EstadoPipeline) -> dict:
        r = extrair_documento(estado["documento"], estado["idioma_execucao"], ancoras, cfg, cliente, cache, modo)
        return {"janelas": r.janelas, "riscos_brutos": r.riscos, "registros_llm": r.registros,
                "eventos": estado.get("eventos", []) + r.eventos}
    return no
