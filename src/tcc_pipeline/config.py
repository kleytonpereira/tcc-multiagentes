"""Le a configuracao de config/padrao.toml. Trocar modelo ou motor e mudar so aquele arquivo."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .corpus import RAIZ

PADRAO = RAIZ / "config" / "padrao.toml"


class ConfigExtrator(BaseModel):
    modelo: str
    usar_ancoras: bool
    janela_palavras: int
    sobreposicao_palavras: int
    num_ctx: int
    num_predict: int
    temperatura: float
    seed: int
    novas_tentativas: int


class ConfigGuardrails(BaseModel):
    tamanho_maximo_caracteres: int
    limiar_trecho: int
    max_janelas: int = 60
    tempo_maximo_chamada_s: int = 300
    verificar_sustentacao: bool = False


class ConfigConsolidador(BaseModel):
    limiar_texto: float
    limiar_sentido: float


class ConfigAnalista(BaseModel):
    motor: str


class Config(BaseModel):
    idioma_execucao: Literal["pt", "en"]
    extrator: ConfigExtrator
    guardrails: ConfigGuardrails
    consolidador: ConfigConsolidador
    analista: ConfigAnalista


def carregar_config(caminho: Path | None = None) -> Config:
    return Config(**tomllib.loads((caminho or PADRAO).read_text()))
