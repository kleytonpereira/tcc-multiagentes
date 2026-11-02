"""Os motores do analista: encoder + LogReg, TF-IDF + SVM e LLM few-shot dinamico."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np

from .base import CLASSES, Predicao, predicoes
from .embeddings import embeddings


def _proba_sklearn(modelo, X) -> np.ndarray:
    """Igual a `_proba` da selecao. O SVM nao da probabilidade: e uma escala derivada da distancia, nao calibrada."""
    if hasattr(modelo, "predict_proba"):
        P = modelo.predict_proba(X)
    else:
        d = modelo.decision_function(X)
        P = np.exp(d - d.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    colunas = list(modelo.classes_)
    return np.column_stack([P[:, colunas.index(c)] if c in colunas else np.zeros(len(P)) for c in CLASSES])


class MotorEncoderLogReg:
    def __init__(self, nome: str, encoder: str, arquivo: Path, limiar: float | None, dispositivo: str = "cpu"):
        self.nome, self.encoder, self.limiar, self.dispositivo = nome, encoder, limiar, dispositivo
        self.versao = f"{encoder}+{Path(arquivo).parent.name}"
        self.modelo = joblib.load(arquivo)

    def classificar(self, textos: list[str]) -> list[Predicao]:
        if not textos:
            return []
        return predicoes(_proba_sklearn(self.modelo, embeddings(self.encoder, textos, self.dispositivo)), self.nome, self.versao)


class MotorTfidfSvm:
    def __init__(self, nome: str, arquivo: Path, limiar: float | None):
        self.nome, self.limiar, self.versao = nome, limiar, f"tfidf_svm+{Path(arquivo).parent.name}"
        self.modelo = joblib.load(arquivo)

    def classificar(self, textos: list[str]) -> list[Predicao]:
        if not textos:
            return []
        return predicoes(_proba_sklearn(self.modelo, np.array(textos, dtype=object)), self.nome, self.versao)


# ---------------------------------------------------------------- LLM few-shot
LETRAS = ["A", "B", "C"]
_CABECALHO = {
    "pt": ("Você classifica enunciados de risco de projeto de software na taxonomia do SEI (Carr et al., 1993) em UMA das 3 classes:\n"
           "A) Engenharia de Produto — risco no PRODUTO entregável: requisitos, projeto, codificação e teste "
           "unitário, integração e teste, especialidades de engenharia.\n"
           "B) Ambiente de Desenvolvimento — risco no MEIO de produzir: processo de desenvolvimento, sistema "
           "(ferramentas) de desenvolvimento, processo de gestão, métodos de gestão, ambiente de trabalho.\n"
           "C) Restrições de Programa — fatores EXTERNOS ao controle direto do projeto: recursos (orçamento, "
           "prazo, pessoal, instalações), contrato, interfaces do programa (cliente, subcontratados, "
           "fornecedores, outros projetos).\n\n"
           "Regras: (1) classifique pela ORIGEM do risco, nunca pela consequência (atrasar o cronograma não "
           "torna o risco de prazo); (2) vários fatores: a origem predominante; empate: a classe mais interna "
           "(A antes de B antes de C); (3) A × B: o risco está no produto entregável ou no meio de produzi-lo? "
           "(requisito ambíguo = A; ferramenta inadequada = B); (4) B × C: sob controle do projeto (B) ou "
           "externo (C)? (processo mal definido = B; orçamento cortado pela diretoria = C)."
           "\n\nResponda APENAS com a letra da alternativa, sem explicação.\n\nExemplos:\n\n"),
    "en": ("You classify software project risk statements in the SEI taxonomy (Carr et al., 1993) into ONE of 3 classes:\n"
           "A) Product Engineering — risk in the deliverable PRODUCT: requirements, design, code and unit test, "
           "integration and test, engineering specialties.\n"
           "B) Development Environment — risk in the MEANS of producing it: development process, development "
           "system (tools), management process, management methods, work environment.\n"
           "C) Program Constraints — factors EXTERNAL to the project's direct control: resources (budget, "
           "schedule, staff, facilities), contract, program interfaces (customer, subcontractors, suppliers, "
           "other projects).\n\n"
           "Rules: (1) classify by the ORIGIN of the risk, never by its consequence (delaying the schedule does "
           "not make it a schedule risk); (2) several factors: the predominant origin; tie: the innermost class "
           "(A before B before C); (3) A × B: is the risk in the deliverable product or in the means of producing "
           "it? (ambiguous requirement = A; inadequate tool = B); (4) B × C: under the project's control (B) or "
           "external (C)? (poorly defined process = B; budget cut by the board = C)."
           "\n\nAnswer ONLY with the letter of the option, with no explanation.\n\nExamples:\n\n"),
}
_RISCO = {"pt": ('Risco: "{}"', "Resposta:"), "en": ('Risk: "{}"', "Answer:")}


def definicoes_de_classe(idioma: str) -> str:
    """As classes e as regras do motor LLM, sem os exemplos: e o que o C0 recebe."""
    return _CABECALHO[idioma].split({"pt": "\n\nResponda APENAS", "en": "\n\nAnswer ONLY"}[idioma])[0].split("\n", 1)[1]


def corta(texto: str, max_palavras: int = 300) -> str:
    p = str(texto).split()
    return " ".join(p[:max_palavras]) + (" [...]" if len(p) > max_palavras else "")


def monta_sistema(exemplos: list[tuple[str, str]], idioma: str) -> str:
    risco, resposta = _RISCO[idioma]
    return _CABECALHO[idioma] + "\n\n".join(f"{risco.format(corta(t, 60))}\n{resposta} {l}" for t, l in exemplos)


class ClienteLetras(Protocol):
    def probabilidades(self, sistema: str, usuario: str) -> list[float]: ...


class ClienteOllamaLetras:
    """Le a probabilidade das letras A, B e C no primeiro token da resposta."""

    def __init__(self, modelo: str, num_ctx: int = 4096, seed: int = 42, tempo_maximo_s: float = 300):
        import ollama
        self.o, self.modelo, self.num_ctx, self.seed = ollama.Client(timeout=tempo_maximo_s), modelo, num_ctx, seed

    def probabilidades(self, sistema: str, usuario: str) -> list[float]:
        r = self.o.chat(model=self.modelo, messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
                        think=False, keep_alive="5m", logprobs=True, top_logprobs=20,
                        options={"temperature": 0, "seed": self.seed, "num_predict": 6, "num_ctx": self.num_ctx})
        p = dict.fromkeys(LETRAS, 0.0)
        if r.logprobs:
            for t in r.logprobs[0].top_logprobs:
                letra = t.token.strip().strip('"*_').upper()
                if letra in p:
                    p[letra] += math.exp(t.logprob)
        return [p[l] for l in LETRAS]


class MotorLLMDinamico:
    """Few-shot por enunciado: os 8 exemplos de treino mais parecidos, do menos para o mais parecido."""

    def __init__(self, nome: str, modelo_llm: str, textos: list[str], classes: list[str], encoder: str, idioma: str,
                 limiar: float | None, cliente: ClienteLetras | None = None, E_treino: np.ndarray | None = None, k: int = 8):
        self.nome, self.limiar, self.idioma, self.encoder, self.k = nome, limiar, idioma, encoder, k
        self.versao = f"{modelo_llm}+{encoder}+k{k}"
        self.textos, self.classes = list(textos), list(classes)
        self.E = embeddings(encoder, self.textos) if E_treino is None else E_treino
        self.cliente = cliente or ClienteOllamaLetras(modelo_llm)

    def classificar(self, textos: list[str]) -> list[Predicao]:
        return self.classificar_com_embeddings(textos, embeddings(self.encoder, textos)) if textos else []

    def classificar_com_embeddings(self, textos: list[str], Q: np.ndarray) -> list[Predicao]:
        risco, resposta = _RISCO[self.idioma]
        P = []
        for t, q in zip(textos, Q):
            viz = np.argsort(-(self.E @ q))[:self.k][::-1]
            sistema = monta_sistema([(self.textos[i], LETRAS[CLASSES.index(self.classes[i])]) for i in viz], self.idioma)
            p = np.array(self.cliente.probabilidades(sistema, f"{risco.format(corta(t))}\n{resposta}"))
            # sem massa nas letras o modelo nao respondeu: vira distribuicao uniforme, com confianca baixa
            P.append(p / p.sum() if p.sum() > 0 else np.full(3, 1 / 3))
        return predicoes(np.array(P), self.nome, self.versao)
