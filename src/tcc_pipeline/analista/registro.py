"""Carrega um motor pelo nome da configuracao. Le so arquivos de modelo, nunca as predicoes seladas."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..corpus import EXPERIMENTOS
from .base import Motor
from .embeddings import E5
from .motores import MotorEncoderLogReg, MotorLLMDinamico, MotorTfidfSvm

SELECAO = EXPERIMENTOS / "selecao"
FINAL = SELECAO / "modelo_final"
S335 = "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir"
NOMES_SELECAO = {"e5_logreg": "multilingual-e5-base + LogReg", "serafim335_logreg": "Serafim-335m + LogReg",
                 "tfidf_svm": "TF-IDF palavras + SVM linear", "qwen3_dinamico": "Qwen3-8B few-shot dinâmico (kNN)"}
MOTORES = {"pt": list(NOMES_SELECAO), "en": ["e5_logreg", "tfidf_svm", "qwen3_dinamico"]}
ARQ_LIMIARES = {"pt": SELECAO / "limiares_desenvolvimento.json", "en": SELECAO / "limiares_desenvolvimento_en.json"}


def limiar_do_motor(nome: str, idioma: str) -> float | None:
    return json.loads(ARQ_LIMIARES[idioma].read_text())["motores"][NOMES_SELECAO[nome]]["limiar"]


def _arquivo(nome: str, idioma: str) -> Path:
    if idioma == "en":
        return FINAL / "en" / nome / "classificador.joblib"
    return {"e5_logreg": FINAL / "classificador.joblib",
            "serafim335_logreg": FINAL / "motores" / "serafim335_logreg" / "classificador.joblib",
            "tfidf_svm": FINAL / "motores" / "tfidf_svm" / "classificador.joblib"}[nome]


def carregar_motor(nome: str, idioma: str, modelo_llm: str = "qwen3:8b") -> Motor:
    if nome not in MOTORES[idioma]:
        raise ValueError(f"o motor {nome} nao existe para o idioma {idioma}")
    limiar = limiar_do_motor(nome, idioma)
    if nome == "tfidf_svm":
        return MotorTfidfSvm(nome, _arquivo(nome, idioma), limiar)
    if nome == "qwen3_dinamico":
        t = pd.read_csv(FINAL / "treino.csv")
        encoder = S335 if idioma == "pt" else E5
        return MotorLLMDinamico(nome, modelo_llm, t[f"texto_{idioma}"].astype(str).tolist(), t.classe.tolist(), encoder, idioma, limiar)
    return MotorEncoderLogReg(nome, E5 if nome == "e5_logreg" else S335, _arquivo(nome, idioma), limiar)
