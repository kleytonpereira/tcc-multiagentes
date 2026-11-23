"""Monta o grafo com os nos reais, em uma das tres configuracoes comparadas, e roda um documento.

C0: um prompt so, que extrai e classifica. C1: extrator + analista. C2: C1 + consolidador.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from .analista.base import Motor
from .analista.c0 import no_analista_c0
from .analista.registro import carregar_motor
from .bloqueio import ListaBloqueio
from .config import Config, carregar_config
from .consolidador import SEM_CONSOLIDAR, no_consolidador
from .corpus import DADOS, RAIZ
from .esquema import Documento, EstadoPipeline
from .extrator.llm import ClienteLLM, ClienteOllama
from .extrator.no import no_extrator
from .extrator.prompt import C0, PIPELINE, carregar_ancoras
from .grafo import Nos, construir_grafo
from .guardrails.g1 import no_g1
from .guardrails.g2 import no_g2
from .guardrails.g3 import Perfil, no_analista, no_g3
from .guardrails.g4 import no_g4
from .rastreamento import criar_rastreador
from .saida import gravar

EXECUCOES = RAIZ / "execucoes"
Configuracao = Literal["C0", "C1", "C2"]


def montar_grafo(cfg: Config, cliente: ClienteLLM, bloqueio: ListaBloqueio, cache: Path | None = None,
                 motor: Motor | None = None, perfil: Perfil | None = None, configuracao: Configuracao | None = None, verificador=None, rastreador=None, modo_extrator=None):
    """Sem motor e sem configuracao, o grafo para no G2: e o que o piloto usa."""
    ancoras = carregar_ancoras()
    if configuracao is None and motor is not None:
        configuracao = "C2"
    if configuracao in ("C1", "C2") and motor is None:
        raise ValueError(f"a configuracao {configuracao} precisa de um motor")
    resto = {}
    if configuracao:
        c = cfg.consolidador
        limiares = dict(limiar_texto=c.limiar_texto, limiar_sentido=c.limiar_sentido) if configuracao == "C2" else SEM_CONSOLIDAR
        analista = no_analista_c0(cfg.extrator.modelo, perfil) if configuracao == "C0" else no_analista(motor, perfil)
        resto = dict(analista=analista, g3=no_g3, consolidador=no_consolidador(**limiares), g4=no_g4)
    return construir_grafo(Nos(
        g1=no_g1(cfg, bloqueio),
        extrator=no_extrator(cfg, cliente, ancoras if cfg.extrator.usar_ancoras else None, cache, modo_extrator or (C0 if configuracao == "C0" else PIPELINE)),
        g2=no_g2(cfg.guardrails.limiar_trecho, {a.id for a in ancoras}, verificador),
        **resto,
    ), rastreador)


def rodar(grafo, doc: Documento, idioma: str, ao_concluir_no: Callable[[str], None] | None = None) -> EstadoPipeline:
    """Com `ao_concluir_no`, avisa o fim de cada no: e o que a tela de progresso mostra."""
    inicial = {"documento": doc, "idioma_execucao": idioma, "eventos": []}
    if ao_concluir_no is None:
        return grafo.invoke(inicial)
    estado = inicial
    for tipo, dados in grafo.stream(inicial, stream_mode=["updates", "values"]):
        if tipo == "values":
            estado = dados
        else:
            for nome in dados:
                ao_concluir_no(nome)
    return estado


@dataclass
class Execucao:
    estado: EstadoPipeline
    meta: dict
    pasta: Path
    json: Path
    relatorio: Path


def executar(doc: Documento, configuracao: Configuracao, nome_motor: str | None, idioma: str | None, saida: Path = EXECUCOES,
             sustentacao: bool = False, ao_concluir_no: Callable[[str], None] | None = None) -> Execucao:
    """Carrega o que a configuracao pede, roda o documento e grava JSON e Markdown. Levanta ValueError se a escolha for invalida."""
    cfg = carregar_config()
    idioma = idioma or cfg.idioma_execucao
    nome = "c0" if configuracao == "C0" else (nome_motor or cfg.analista.motor)
    motor = None if configuracao == "C0" else carregar_motor(nome, idioma, cfg.extrator.modelo)
    cliente = ClienteOllama(cfg.extrator.modelo, cfg.guardrails.tempo_maximo_chamada_s)
    rastreador = criar_rastreador()
    verificador = None
    if sustentacao or cfg.guardrails.verificar_sustentacao:
        from .guardrails.sustentacao import VerificadorNLI
        verificador = VerificadorNLI()
    grafo = montar_grafo(cfg, cliente, ListaBloqueio.carregar(), EXECUCOES / "cache_extracao", motor, Perfil.carregar(DADOS / f"perfil_{idioma}.npz"),
                         configuracao, verificador, rastreador)
    try:
        if rastreador:
            with rastreador.execucao(dict(configuracao=configuracao, motor=nome, idioma=idioma, documento=doc.id)):
                estado = rodar(grafo, doc, idioma, ao_concluir_no)
        else:
            estado = rodar(grafo, doc, idioma, ao_concluir_no)
    finally:
        cliente.descarrega()
    agora = datetime.now()
    meta = dict(configuracao=configuracao, motor=nome, versao_motor=getattr(motor, "versao", cfg.extrator.modelo), limiar=getattr(motor, "limiar", None),
                modelo=cfg.extrator.modelo, digest=cliente.digest, idioma=idioma, parametros=cfg.model_dump(), data=agora.isoformat(timespec="seconds"))
    pasta = saida / f"{agora:%Y%m%d-%H%M%S}-{doc.id}-{configuracao}-{nome}-{idioma}"
    j, m = gravar(estado, meta, pasta)
    return Execucao(estado, meta, pasta, j, m)
