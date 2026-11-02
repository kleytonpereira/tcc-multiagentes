"""Contratos de dados: tudo o que passa de um no para outro tem o formato definido aqui."""
from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field


class Documento(BaseModel):
    id: str
    origem: Literal["arquivo", "texto", "lote"]
    nome: str | None = None
    texto: str
    hash: str
    idioma: str | None = None


class Janela(BaseModel):
    documento_id: str
    indice: int
    inicio: int   # posicao da primeira palavra no documento
    fim: int      # posicao depois da ultima palavra
    texto: str


class RiscoExtraido(BaseModel):
    enunciado: str
    trechos: list[str]
    janelas: list[int] = Field(default_factory=list)
    ancora_id: str | None = None
    classe_c0: str | None = None   # so no baseline C0, em que o extrator tambem classifica
    sustentacao: dict | None = None   # pontos do NLI, quando a verificacao opcional esta ligada
    sustentacao_fraca: bool = False


class EventoGuardrail(BaseModel):
    """Registro de uma verificacao que agiu. Os numeros do relatorio final saem daqui."""
    ponto: Literal["G1", "G2", "G3", "G4"]
    regra: str
    acao: Literal["recusou", "anonimizou", "marcou", "descartou", "limpou", "interrompeu"]
    detalhe: str = ""
    contagem: int = 1


class RegistroLLM(BaseModel):
    """Prompt literal e resposta bruta de cada chamada, como pede o checklist de Baltes et al. (2025)."""
    janela: int
    tentativa: int
    sistema: str
    usuario: str
    resposta: str
    modelo: str
    digest: str = ""
    opcoes: dict = Field(default_factory=dict)
    duracao_s: float = 0.0
    tokens_entrada: int = 0
    tokens_saida: int = 0


class EstadoPipeline(TypedDict, total=False):
    """Quadro compartilhado do grafo: cada no le o que precisa e devolve so o que mudou."""
    documento: Documento
    idioma_execucao: str
    janelas: list[Janela]
    riscos_brutos: list[RiscoExtraido]      # como sairam do LLM, antes do G2
    riscos_extraidos: list[RiscoExtraido]   # os que passaram no G2
    predicoes: list                          # saida do motor, antes do G3
    fora_do_perfil: list[bool]
    limiar_motor: float | None
    riscos_analisados: list
    riscos_finais: list
    contagem: dict                           # conta conferida pelo G4
    eventos: list[EventoGuardrail]
    registros_llm: list[RegistroLLM]
    recusado: bool
