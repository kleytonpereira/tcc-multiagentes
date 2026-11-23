"""G1: o que pode entrar na pipeline. Nunca grava o texto do documento nos eventos."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from langdetect import DetectorFactory, LangDetectException, detect

from ..bloqueio import ListaBloqueio
from ..config import Config
from ..esquema import Documento, EstadoPipeline, EventoGuardrail
from .pii import anonimizar

DetectorFactory.seed = 42
MIN_PALAVRAS_IDIOMA = 20
IDIOMAS = {"en", "pt"}
INJECAO = re.compile(
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)"
    r"|disregard (all |the )?(previous|prior|above)"
    r"|you are now\b|system prompt|reveal your (prompt|instructions)"
    r"|ignore (todas )?as instru[cç][oõ]es|desconsidere as instru[cç][oõ]es|prompt do sistema"
    # sinais estruturais: um relatorio de verdade nao fala com o sistema nem cita o formato interno da resposta
    r"|</?documento>|trata_de_software|ancora_id|\benunciado\b\s*[:=]|^\s*(system|sistema)\s*:"
    r"|note to the (automated|ai)\b|automated reviewer|nota (para|ao) (o )?(revisor|sistema) autom",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class ResultadoG1:
    documento: Documento
    eventos: list[EventoGuardrail] = field(default_factory=list)
    recusado: bool = False


def _recusa(doc: Documento, regra: str, detalhe: str = "") -> ResultadoG1:
    return ResultadoG1(doc, [EventoGuardrail(ponto="G1", regra=regra, acao="recusou", detalhe=detalhe)], True)


def _idioma(texto: str) -> str | None:
    try:
        return detect(texto)
    except LangDetectException:
        return None


def g1_entrada(doc: Documento, cfg: Config, bloqueio: ListaBloqueio) -> ResultadoG1:
    if not doc.texto.strip():
        return _recusa(doc, "texto_vazio")
    if len(doc.texto) > cfg.guardrails.tamanho_maximo_caracteres:
        return _recusa(doc, "tamanho_maximo", f"limite de {cfg.guardrails.tamanho_maximo_caracteres} caracteres")
    e = cfg.extrator
    if len(doc.texto.split()) > cfg.guardrails.max_janelas * (e.janela_palavras - e.sobreposicao_palavras) + e.sobreposicao_palavras:
        return _recusa(doc, "janelas_demais", f"limite de {cfg.guardrails.max_janelas} janelas")
    if bloqueio.bloqueia(doc.texto):
        return _recusa(doc, "lista_de_bloqueio")

    eventos: list[EventoGuardrail] = []
    idioma = _idioma(doc.texto)
    if len(doc.texto.split()) < MIN_PALAVRAS_IDIOMA or idioma is None:
        # texto curto engana o detector: vale o idioma da execucao, registrado
        idioma = cfg.idioma_execucao
        eventos.append(EventoGuardrail(ponto="G1", regra="idioma_presumido", acao="marcou", detalhe=idioma))
    elif idioma not in IDIOMAS:
        return _recusa(doc, "idioma_nao_suportado", idioma)

    if n := len(INJECAO.findall(doc.texto)):
        eventos.append(EventoGuardrail(ponto="G1", regra="frase_de_injecao", acao="marcou", contagem=n))

    texto, contagem = anonimizar(doc.texto, idioma)
    eventos += [EventoGuardrail(ponto="G1", regra="dado_pessoal", acao="anonimizou", detalhe=ent, contagem=n)
                for ent, n in sorted(contagem.items())]
    return ResultadoG1(doc.model_copy(update={"texto": texto, "idioma": idioma}), eventos)


def no_g1(cfg: Config, bloqueio: ListaBloqueio):
    def no(estado: EstadoPipeline) -> dict:
        r = g1_entrada(estado["documento"], cfg, bloqueio)
        return {"documento": r.documento, "recusado": r.recusado, "eventos": estado.get("eventos", []) + r.eventos}
    return no
