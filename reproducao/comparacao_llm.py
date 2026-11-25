"""LLM local via Ollama para o notebook de comparacao: resposta por texto E leitura de probabilidades.

Cada pergunta e de multipla escolha com ALTERNATIVAS DE UMA LETRA (A, B, C... ), entao a resposta e
um unico token. Com `logprobs` do Ollama le-se a distribuicao do primeiro token restrita as letras
permitidas ("modelo de decisao"): nunca cai fora de formato e da probabilidades para calibrar.

Calibracao contextual: Zhao et al., "Calibrate Before Use", ICML 2021 (divide as probabilidades pelas
obtidas com entradas sem conteudo). Tecnica fundamentada na literatura; o codigo e proprio.
Respostas ficam em cache (jsonl) por (modelo, prompt, texto): reexecutar o notebook nao repete chamadas.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from comparacao_lib import CACHE, CLASSES, ELEM_CLASSE, ELEMENTOS, SEED

LETRAS_CLASSE = ["A", "B", "C"]
LETRAS_ELEM = [chr(ord("A") + i) for i in range(len(ELEMENTOS))]

DEF_CLASSE = (
    "A) Engenharia de Produto — risco no PRODUTO entregável: requisitos, projeto, codificação e teste "
    "unitário, integração e teste, especialidades de engenharia.\n"
    "B) Ambiente de Desenvolvimento — risco no MEIO de produzir: processo de desenvolvimento, sistema "
    "(ferramentas) de desenvolvimento, processo de gestão, métodos de gestão, ambiente de trabalho.\n"
    "C) Restrições de Programa — fatores EXTERNOS ao controle direto do projeto: recursos (orçamento, "
    "prazo, pessoal, instalações), contrato, interfaces do programa (cliente, subcontratados, "
    "fornecedores, outros projetos)."
)
REGRAS = (
    "Regras: (1) classifique pela ORIGEM do risco, nunca pela consequência (atrasar o cronograma não "
    "torna o risco de prazo); (2) vários fatores: a origem predominante; empate: a classe mais interna "
    "(A antes de B antes de C); (3) A × B: o risco está no produto entregável ou no meio de produzi-lo? "
    "(requisito ambíguo = A; ferramenta inadequada = B); (4) B × C: sob controle do projeto (B) ou "
    "externo (C)? (processo mal definido = B; orçamento cortado pela diretoria = C)."
)
_ELEM_PT = {
    "Requirements": "Requisitos", "Design": "Projeto", "Code and Unit Test": "Código e teste unitário",
    "Integration and Test": "Integração e teste", "Engineering Specialties": "Especialidades de engenharia",
    "Development Process": "Processo de desenvolvimento", "Development System": "Sistema de desenvolvimento",
    "Management Process": "Processo de gestão", "Management Methods": "Métodos de gestão",
    "Work Environment": "Ambiente de trabalho", "Resources": "Recursos", "Contract": "Contrato",
    "Program Interfaces": "Interfaces do programa"}
_CLASSE_PT = {"Product Engineering": "Engenharia de Produto", "Development Environment":
              "Ambiente de Desenvolvimento", "Program Constraints": "Restrições de Programa"}


def _def_elem() -> str:
    linhas = []
    for c in CLASSES:
        linhas.append(f"[{_CLASSE_PT[c]}]")
        for e in ELEMENTOS:
            if ELEM_CLASSE[e] == c:
                linhas.append(f"{LETRAS_ELEM[ELEMENTOS.index(e)]}) {_ELEM_PT[e]}")
    return "\n".join(linhas)


def _sha(*p) -> str:
    h = hashlib.sha1()
    for x in p:
        h.update(str(x).encode("utf-8"))
    return h.hexdigest()[:16]


def corta(txt: str, max_pal: int = 300) -> str:
    pal = str(txt).split()
    return " ".join(pal[:max_pal]) + (" [...]" if len(pal) > max_pal else "")


def monta_sistema(tarefa: str, exemplos: list[tuple[str, str]]) -> str:
    """exemplos: [(texto_pt, letra)]. tarefa: 'classe' ou 'elemento'."""
    if tarefa == "classe":
        cab = ("Você classifica enunciados de risco de projeto de software na taxonomia do SEI "
               "(Carr et al., 1993) em UMA das 3 classes:\n" + DEF_CLASSE + "\n\n" + REGRAS)
    else:
        cab = ("Você classifica enunciados de risco de projeto de software no ELEMENTO da taxonomia do SEI "
               "(Carr et al., 1993). Escolha UMA alternativa:\n" + _def_elem() + "\n\n"
               "Classifique pela ORIGEM do risco, nunca pela consequência; com vários fatores, "
               "escolha a origem predominante.")
    ex = "\n\n".join(f'Risco: "{corta(t, 60)}"\nResposta: {l}' for t, l in exemplos)
    return (cab + "\n\nResponda APENAS com a letra da alternativa, sem explicação.\n\nExemplos:\n\n" + ex)


class Ollama:
    """Chamada com cache. `modelo`: nome no Ollama. `think` so e enviado se o modelo aceitar."""

    def __init__(self, modelo: str, num_ctx: int = 4096):
        import ollama
        self.o, self.modelo, self.num_ctx = ollama, modelo, num_ctx
        self.arq = CACHE / f"llm_{modelo.replace(':', '_').replace('/', '_')}.jsonl"
        self.cache = {}
        if self.arq.exists():
            for ln in self.arq.read_text().splitlines():
                d = json.loads(ln)
                self.cache[d["k"]] = d
        self.usa_think = True
        self.chamadas = 0

    def disponivel(self) -> bool:
        try:
            nomes = [m.model for m in self.o.list().models]
        except Exception:
            nomes = []
        return any(n == self.modelo or n.split(":")[0] == self.modelo for n in nomes)

    def descarrega(self):
        try:
            self.o.generate(model=self.modelo, prompt="", keep_alive=0)
        except Exception:
            pass

    def pergunta(self, sistema: str, texto: str, letras: list[str]) -> dict:
        k = _sha(self.modelo, self.num_ctx, sistema, texto)
        if k in self.cache:
            return self.cache[k]
        msgs = [{"role": "system", "content": sistema},
                {"role": "user", "content": f'Risco: "{texto}"\nResposta:'}]
        kw = dict(model=self.modelo, messages=msgs, keep_alive="10m",
                  options={"temperature": 0, "seed": SEED, "num_predict": 6, "num_ctx": self.num_ctx},
                  logprobs=True, top_logprobs=20)
        try:
            r = self.o.chat(**kw, think=False) if self.usa_think else self.o.chat(**kw)
        except Exception as e:
            if self.usa_think and "think" in str(e).lower():
                self.usa_think = False
                r = self.o.chat(**kw)
            else:
                raise
        self.chamadas += 1
        saida = (r["message"]["content"] or "").strip()
        p = dict.fromkeys(letras, 0.0)
        lps = r.get("logprobs") or getattr(r, "logprobs", None) or []
        if lps:
            for tl in lps[0].top_logprobs:
                t = tl.token.strip().strip('"*_').upper()
                if t in p:
                    p[t] += math.exp(tl.logprob)
        d = {"k": k, "texto": saida, "p": [p[l] for l in letras]}
        self.cache[k] = d
        with open(self.arq, "a") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return d


def letra_do_texto(saida: str, letras: list[str]):
    s = saida.strip().strip('"*_(').upper()
    return s[0] if s and s[0] in letras else None


SEM_CONTEUDO = ["N/D", "Texto não informado.", "[...]", "xxxx"]


def prediz(ol: Ollama, sistema: str, textos: list[str], letras: list[str], rotulos: list[str]):
    """Devolve dict com: pred_texto (com fallback contado), pred_prob, pred_calib, P (n x K), falhas."""
    cf = np.array([ol.pergunta(sistema, t, letras)["p"] for t in SEM_CONTEUDO])
    cf = cf.mean(0)
    cf = cf / max(cf.sum(), 1e-12)
    cf = np.where(cf <= 1e-6, 1e-6, cf)
    P, pt, falhas, exemplos = [], [], 0, []
    t0 = time.time()
    for i, t in enumerate(textos, 1):
        d = ol.pergunta(sistema, corta(t), letras)
        P.append(d["p"])
        l = letra_do_texto(d["texto"], letras)
        if l is None:
            falhas += 1
            if len(exemplos) < 3:
                exemplos.append(d["texto"][:60])
        pt.append(l)
        if i % 50 == 0:
            print(f"   {i}/{len(textos)}  {time.time() - t0:.0f}s", flush=True)
    P = np.array(P)
    Pn = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    prob = [rotulos[j] for j in P.argmax(1)]
    calib = [rotulos[j] for j in (Pn / cf).argmax(1)]
    base = rotulos[0]    # fallback de formato: imputa a 1a alternativa, mas a taxa e REPORTADA
    texto = [rotulos[letras.index(l)] if l else base for l in pt]
    return dict(pred_texto=texto, pred_prob=prob, pred_calib=calib, P=P, cf=cf, falhas=falhas,
                exemplos_falha=exemplos, segundos=time.time() - t0,
                massa_nas_letras=float(P.sum(1).mean()))


def escolhe_exemplos(D, pool: np.ndarray, coluna_y: str, rotulos: list[str], por_rotulo: int,
                     max_pal: int = 40, seed: int = SEED):
    """Few-shot: `por_rotulo` itens de cada rotulo, curtos, sorteados do `pool` (nunca do teste)."""
    rng = np.random.default_rng(seed)
    out = []
    for r in rotulos:
        cand = [i for i in pool if D.at[i, coluna_y] == r and D.at[i, "texto_pt"]
                and len(str(D.at[i, "texto_pt"]).split()) <= max_pal]
        rng.shuffle(cand)
        out += [(int(i), r) for i in cand[:por_rotulo]]
    rng.shuffle(out)       # intercala os rotulos (evita vies de ordem; Lu et al., 2022)
    return out
