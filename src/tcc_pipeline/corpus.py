"""Caminhos do corpus do TCC e leitura dos relatorios longos do LLIS.

So le colunas sem rotulo: nada aqui toca em voto ou rotulo por item dos 100 do teste neutro.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
# Pasta com o corpus e os resultados dos experimentos, que nao vem com o repositorio (licencas das fontes).
EXPERIMENTOS = Path(os.environ.get("TCC_EXPERIMENTOS", RAIZ / "experimentos"))
LONGOS = EXPERIMENTOS / "datasets-sei" / "llis_longos_extrator.csv"
ANCORAS = EXPERIMENTOS / "datasets-sei" / "sei_tbq_ancoras_pt.csv"
MAPA_LLIS = EXPERIMENTOS / "rotulagem_llis" / "mapa_ids.csv"
ITENS = EXPERIMENTOS / "traducao" / "itens.csv"
TRADUCAO = EXPERIMENTOS / "traducao" / "traducao_final.csv"

DADOS = RAIZ / "dados"
LIMPOS = DADOS / "relatorios_limpos.csv"
PILOTO = DADOS / "relatorios_piloto.csv"
BLOQUEIO = DADOS / "bloqueio.json"


def normalizar(texto: str) -> str:
    """Minusculas, sem pontuacao e com espacos simples: compara textos sem depender da grafia."""
    return re.sub(r"\W+", " ", str(texto)).lower().strip()


def hash_texto(texto: str) -> str:
    return hashlib.sha256(normalizar(texto).encode()).hexdigest()


def texto_relatorio(linha) -> str:
    """Titulo, licao, evento e recomendacao de um relatorio, sem campos vazios."""
    partes = [linha.get(c) for c in ("titulo", "licao", "evento", "recomendacao")]
    return "\n\n".join(str(p).strip() for p in partes if pd.notna(p) and str(p).strip())


def carregar_longos() -> pd.DataFrame:
    return pd.read_csv(LONGOS)


def carregar_itens() -> pd.DataFrame:
    """Itens do corpus traduzido, so com as colunas necessarias para separar os dados."""
    return pd.read_csv(ITENS, usecols=["rid", "fonte", "teste", "en"])
