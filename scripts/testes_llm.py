"""Testes dos LLMs em um arquivo so, com LangGraph: roda os modelos do Ollama, mede e escreve o relatorio.

Duas tarefas, as mesmas em que o TCC usa LLM:
  classificacao  o LLM escolhe a classe SEI. Tem rotulo, entao mede F1, IC, kappa, Garcia, prata, ECE e tempo.
  extracao       o LLM extrai riscos de um relatorio do piloto pela pipeline. Nao ha gabarito: so conta riscos e falhas.

Uso:
  uv run --no-sync python scripts/testes_llm.py classificacao --modelos qwen3:8b llama3.1:8b --estrategias dinamico estatico
  uv run --no-sync python scripts/testes_llm.py classificacao --modelos qwen3:8b --amostra 30
  uv run --no-sync python scripts/testes_llm.py extracao --modelos qwen3:8b --relatorios 3

O grafo:
  carregar -> proximo -+-> classificar -> medir -+-> proximo (ate acabar a lista) -> relatorio
                       +-> extrair --------------+

So le o desenvolvimento (588 itens) e o piloto: o cofre e os 100 do teste neutro ficam de fora. O resultado e exploratorio:
nao muda a selecao, que ja foi selada. Um LLM de cada vez na GPU. Se a rodada parar, rode de novo: as respostas ficam em cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, Callable, TypedDict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph
from sklearn.metrics import confusion_matrix, f1_score

from tcc_pipeline.analista.base import CLASSES
from tcc_pipeline.analista.embeddings import E5, embeddings
from tcc_pipeline.analista.motores import _RISCO, LETRAS, corta, monta_sistema
from tcc_pipeline.corpus import EXPERIMENTOS, PILOTO
from tcc_pipeline.metricas import SEED, mcnemar_exato, resumo

SELECAO = EXPERIMENTOS / "selecao"
TREINO = SELECAO / "modelo_final" / "treino.csv"
SAIDA = EXPERIMENTOS / "pipeline" / "testes_llm"
SERAFIM = "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir"
ENCODER = {"pt": SERAFIM, "en": E5}     # os mesmos vizinhos da selecao, em cada idioma
VIZINHOS, POR_CLASSE, MAX_PALAVRAS = 8, 4, 40
OPCOES = {"temperature": 0, "seed": SEED, "num_predict": 6, "num_ctx": 4096}


class ClienteLetras:
    """Pergunta ao Ollama e le a probabilidade de A, B e C no primeiro token. Guarda cada resposta em disco."""

    def __init__(self, modelo: str, cache: Path, tempo_maximo_s: float = 300):
        import ollama
        self.o, self.modelo = ollama.Client(timeout=tempo_maximo_s), modelo
        self.digest = next((m.digest for m in self.o.list().models if m.model == modelo), "")
        if not self.digest:
            raise ValueError(f"modelo {modelo} nao esta instalado no Ollama")
        cache.mkdir(parents=True, exist_ok=True)
        self.arquivo = cache / f"{re.sub(r'[^a-z0-9.]+', '_', modelo.lower())}.jsonl"
        self.memo = {}
        if self.arquivo.exists():
            self.memo = {d["k"]: d for d in map(json.loads, self.arquivo.read_text().splitlines())}

    def probabilidades(self, sistema: str, usuario: str) -> dict:
        k = hashlib.sha256(json.dumps([self.digest, OPCOES, sistema, usuario], sort_keys=True).encode()).hexdigest()[:24]
        if k in self.memo:
            return self.memo[k]
        t0 = time.time()
        r = self.o.chat(model=self.modelo, messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
                        think=False, keep_alive="5m", logprobs=True, top_logprobs=20, options=OPCOES)
        p = dict.fromkeys(LETRAS, 0.0)
        if r.logprobs:
            for t in r.logprobs[0].top_logprobs:
                letra = t.token.strip().strip('"*_').upper()
                if letra in p:
                    p[letra] += math.exp(t.logprob)
        d = dict(k=k, p=[p[l] for l in LETRAS], segundos=time.time() - t0, tokens_entrada=r.prompt_eval_count or 0)
        self.memo[k] = d
        with open(self.arquivo, "a") as f:
            f.write(json.dumps(d) + "\n")
        return d

    def descarrega(self) -> None:
        """Libera a VRAM antes do proximo modelo."""
        self.o.generate(model=self.modelo, prompt="", keep_alive=0)


def vetores_em_cache(cache: Path) -> Callable[[str, list[str]], np.ndarray]:
    """Calcular os vetores na CPU leva minutos: faz uma vez e guarda."""
    def calcula(encoder: str, textos: list[str]) -> np.ndarray:
        cache.mkdir(parents=True, exist_ok=True)
        arq = cache / f"vetores_{hashlib.sha256(json.dumps([encoder, textos]).encode()).hexdigest()[:24]}.npy"
        if arq.exists():
            return np.load(arq)
        E = embeddings(encoder, textos)
        np.save(arq, E)
        return E
    return calcula


# ------------------------------------------------------------------------ dados
def carregar_dev(idioma: str) -> pd.DataFrame:
    """So o desenvolvimento, com as 5 dobras da selecao. O cofre sai aqui, antes de qualquer outra coisa."""
    t = pd.read_csv(TREINO, usecols=["rid", "origem", "grupo", "divisao", "dobra", "classe", f"texto_{idioma}"])
    t = t[t.divisao == "dev"].reset_index(drop=True)
    return t.drop(columns="divisao").rename(columns={f"texto_{idioma}": "texto"}).assign(texto=lambda d: d.texto.fillna("").astype(str))


def sortear(d: pd.DataFrame, amostra: int | None) -> np.ndarray:
    """Amostra proporcional a origem e a classe. Sem amostra, todos os itens."""
    if not amostra or amostra >= len(d):
        return np.arange(len(d))
    estrato = d.origem + "|" + d.classe
    u = pd.Series(np.random.default_rng(SEED).random(len(d)), index=d.index)
    fracao = (u.groupby(estrato).rank() - .5) / estrato.map(estrato.value_counts())
    return np.sort(fracao.nsmallest(amostra).index.to_numpy())


def exemplos_estaticos(d: pd.DataFrame, treino: np.ndarray) -> list[int]:
    """Os mesmos exemplos para todos os itens da dobra: 4 curtos de cada classe, sorteados do treino."""
    rng, out = np.random.default_rng(SEED), []
    for c in CLASSES:
        candidatos = [int(i) for i in treino if d.classe[i] == c and d.texto[i] and len(d.texto[i].split()) <= MAX_PALAVRAS]
        rng.shuffle(candidatos)
        out += candidatos[:POR_CLASSE]
    rng.shuffle(out)
    return out


def classificar_itens(d: pd.DataFrame, itens: np.ndarray, estrategia: str, idioma: str, cliente, E: np.ndarray | None) -> pd.DataFrame:
    """Cada item so ve exemplos das outras dobras: nem ele, nem quase-duplicatas dele, entram no proprio prompt."""
    risco, resposta = _RISCO[idioma]
    estaticos: dict[int, list[int]] = {}
    linhas = []
    for n, u in enumerate(itens, 1):
        treino = np.flatnonzero(d.dobra.to_numpy() != d.dobra[u])
        if estrategia == "dinamico":
            ex = treino[np.argsort(-(E[treino] @ E[u]))[:VIZINHOS]][::-1].tolist()
        else:
            ex = estaticos.setdefault(int(d.dobra[u]), exemplos_estaticos(d, treino))
        assert d.grupo[u] not in set(d.grupo[ex]), "vazamento: quase-duplicata no prompt"
        sistema = monta_sistema([(d.texto[i], LETRAS[CLASSES.index(d.classe[i])]) for i in ex], idioma)
        r = cliente.probabilidades(sistema, f"{risco.format(corta(d.texto[u]))}\n{resposta}")
        p = np.array(r["p"], dtype=float)
        linhas.append(dict(rid=d.rid[u], origem=d.origem[u], classe=d.classe[u], sem_letra=bool(p.sum() == 0), segundos=r["segundos"],
                           tokens_entrada=r["tokens_entrada"], **dict(zip(CLASSES, p / p.sum() if p.sum() > 0 else np.full(3, 1 / 3)))))
        if n % 25 == 0:
            print(f"     {n}/{len(itens)}", flush=True)
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------- medidas
def ece(conf: np.ndarray, ok: np.ndarray, faixas: int = 10) -> float:
    """Diferenca media entre a confianca declarada e o acerto, por faixa de confianca."""
    i = np.minimum((conf * faixas).astype(int), faixas - 1)
    return float(sum((i == b).mean() * abs(ok[i == b].mean() - conf[i == b].mean()) for b in range(faixas) if (i == b).any()))


def de_referencia(nome: str, idioma: str, rids: pd.Series) -> np.ndarray | None:
    """Predicao fora de dobra ja gravada na selecao, nos mesmos itens. None se faltar arquivo ou item."""
    arq = SELECAO / f"oof_{idioma}" / f"{nome}.csv"
    if not arq.exists():
        return None
    r = pd.read_csv(arq).set_index("rid").reindex(rids)
    return None if r[CLASSES].isna().any(axis=None) else np.array(CLASSES, dtype=object)[r[CLASSES].to_numpy().argmax(1)]


def medir(pred: pd.DataFrame, modelo: str, estrategia: str, idioma: str) -> dict:
    P = pred[CLASSES].to_numpy()
    y, p = pred.classe.to_numpy(object), np.array(CLASSES, dtype=object)[P.argmax(1)]
    conf, ok = P.max(1), p == y
    top2 = np.array([y[i] in {CLASSES[j] for j in np.argsort(-P[i])[:2]} for i in range(len(y))])
    m = dict(modelo=modelo, estrategia=estrategia, idioma=idioma, **resumo(y, p, CLASSES))
    for origem in ("garcia", "prata"):
        g = (pred.origem == origem).to_numpy()
        r = resumo(y[g], p[g], CLASSES) if g.sum() > 1 else dict(n=int(g.sum()), f1=None, f1_lo=None, f1_hi=None)
        m |= {f"{origem}_{k}": r[k] for k in ("n", "f1", "f1_lo", "f1_hi")}
    m |= {f"f1_{c}": float(f) for c, f in zip(CLASSES, f1_score(y, p, labels=CLASSES, average=None, zero_division=0))}
    m |= dict(top2=float(top2.mean()), ece=ece(conf, ok), sem_letra=int(pred.sem_letra.sum()), s_por_item=float(pred.segundos.median()),
              tokens_entrada=float(pred.tokens_entrada.median()), matriz=confusion_matrix(y, p, labels=CLASSES).tolist())
    e5 = de_referencia("e5_logreg", idioma, pred.rid)
    if e5 is not None:
        t = mcnemar_exato(y, p, e5)
        m |= dict(e5_f1=resumo(y, e5, CLASSES)["f1"], so_llm_acerta=t["a_so"], so_e5_acerta=t["b_so"], mcnemar_p=t["p"])
    antigo = de_referencia("qwen3_dinamico", idioma, pred.rid) if (modelo, estrategia) == ("qwen3:8b", "dinamico") else None
    if antigo is not None:
        m["reproduz_selecao"] = float((p == antigo).mean())
    return m


def extrair_relatorios(modelo: str, idioma: str, ids: list[str], cache: Path) -> list[dict]:
    """A pipeline real ate os guardrails do extrator. Sem gabarito: conta riscos e falhas, nunca acerto."""
    from tcc_pipeline.bloqueio import ListaBloqueio
    from tcc_pipeline.config import carregar_config
    from tcc_pipeline.entrada import documentos_do_lote
    from tcc_pipeline.execucao import montar_grafo, rodar
    from tcc_pipeline.extrator.llm import ClienteOllama

    cfg = carregar_config()
    cliente = ClienteOllama(modelo, cfg.guardrails.tempo_maximo_chamada_s)
    grafo = montar_grafo(cfg, cliente, ListaBloqueio.carregar(), cache / "extracao" / re.sub(r"[^a-z0-9.]+", "_", modelo.lower()))
    linhas = []
    try:
        for doc in documentos_do_lote(ids):
            s = rodar(grafo, doc, idioma)
            regras = [e.regra for e in s["eventos"]]
            linhas.append(dict(modelo=modelo, digest=cliente.digest, idioma=idioma, documento=doc.id, janelas=len(s["janelas"]), riscos=len(s["riscos_extraidos"]),
                               json_invalido=regras.count("json_invalido"), janelas_perdidas=regras.count("json_invalido_final"),
                               trechos_nao_encontrados=regras.count("trecho_nao_encontrado"), fora_de_escopo=regras.count("janela_fora_de_escopo"),
                               segundos=sum(r.duracao_s for r in s["registros_llm"])))
            print(f"     {modelo} {doc.id}: {linhas[-1]['riscos']} riscos", flush=True)
    finally:
        cliente.descarrega()
    return linhas


def resumir_extracao(linhas: list[dict]) -> dict:
    d = pd.DataFrame(linhas)
    return dict(modelo=d.modelo[0], idioma=d.idioma[0], relatorios=len(d), com_risco=int((d.riscos > 0).sum()), riscos=int(d.riscos.sum()), janelas=int(d.janelas.sum()),
                json_invalido=int(d.json_invalido.sum()), janelas_perdidas=int(d.janelas_perdidas.sum()), trechos_nao_encontrados=int(d.trechos_nao_encontrados.sum()),
                fora_de_escopo=int(d.fora_de_escopo.sum()), minutos=float(d.segundos.sum() / 60))


# ------------------------------------------------------------------------- texto
def _n(v, casas: int = 3) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{casas}f}".replace(".", ",")


def _tabela(cab: list[str], linhas: list[list]) -> str:
    return "\n".join(["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)] + ["| " + " | ".join(map(str, l)) + " |" for l in linhas])


def escrever_relatorio(tarefa: str, resultados: list[dict], opcoes: dict, digests: dict) -> str:
    agora = f"{datetime.now():%d/%m/%Y %H:%M}"
    versoes = "; ".join(f"{m} ({d[:12]})" for m, d in digests.items())
    if tarefa == "extracao":
        linhas = [[r["modelo"], r["idioma"], f"{r['com_risco']} de {r['relatorios']}", r["riscos"], r["json_invalido"], r["janelas_perdidas"],
                   r["trechos_nao_encontrados"], r["fora_de_escopo"], _n(r["minutos"], 1)] for r in resultados]
        return (f"# Teste de extração dos LLMs\n\n{agora}. Modelos: {versoes}. Relatórios do piloto, pela pipeline real.\n\n"
                + _tabela(["Modelo", "Idioma", "Relatórios com risco", "Riscos", "JSON inválido", "Janelas perdidas", "Trechos não encontrados", "Janelas fora de escopo", "Minutos"], linhas)
                + "\n\n**Não há gabarito aqui.** Mais riscos não quer dizer riscos melhores: estes números medem volume e falhas, nunca acerto.\n")
    linhas = [[r["modelo"], r["estrategia"], r["idioma"], r["n"], f"{_n(r['f1'])} [{_n(r['f1_lo'])}; {_n(r['f1_hi'])}]", _n(r["kappa"]),
               f"{_n(r['garcia_f1'])} (n={r['garcia_n']})", f"{_n(r['prata_f1'])} (n={r['prata_n']})", _n(r["top2"]), _n(r["ece"]), r["sem_letra"], _n(r["s_por_item"], 2)] for r in resultados]
    comparacao = [[r["modelo"], r["estrategia"], r["idioma"], _n(r["f1"]), _n(r.get("e5_f1")), r.get("so_llm_acerta", "—"), r.get("so_e5_acerta", "—"), _n(r.get("mcnemar_p"))] for r in resultados]
    matrizes = "\n\n".join(f"**{r['modelo']}, {r['estrategia']}, {r['idioma']}** (linha = rótulo, coluna = previsão)\n\n"
                           + _tabela(["", *CLASSES], [[c, *l] for c, l in zip(CLASSES, r["matriz"])]) for r in resultados)
    repete = [f"- {r['modelo']}, {r['idioma']}: {_n(r['reproduz_selecao'])} dos itens com a mesma classe da seleção." for r in resultados if "reproduz_selecao" in r]
    parcial = any(r["n"] < 588 for r in resultados)
    return (f"# Teste de classificação dos LLMs\n\n{agora}. Modelos: {versoes}. Opções: {json.dumps(opcoes)}. {VIZINHOS} vizinhos no dinâmico; {POR_CLASSE} exemplos por classe no estático.\n\n"
            + ("**Amostra parcial do desenvolvimento:** intervalos largos, serve para conferir o funcionamento, não para comparar modelos.\n\n" if parcial else "")
            + _tabela(["Modelo", "Estratégia", "Idioma", "Itens", "F1 macro [IC 95%]", "κ", "F1 Garcia, humano", "F1 prata, voto de LLMs", "Certa nas 2 primeiras", "ECE", "Sem letra", "s por item"], linhas)
            + "\n\n## Contra o e5 + LogReg, nos mesmos itens\n\n"
            + _tabela(["Modelo", "Estratégia", "Idioma", "F1 do LLM", "F1 do e5", "Só o LLM acerta", "Só o e5 acerta", "McNemar p"], comparacao)
            + ("\n\n## Reprodução da seleção\n\n" + "\n".join(repete) if repete else "")
            + "\n\n## Matrizes de confusão\n\n" + matrizes
            + "\n\n## Como ler\n\n- Só o Garcia tem referência humana. A prata mede concordância com o voto de LLMs, não acerto.\n"
              "- Dados do desenvolvimento, já usados para escolher modelos: o resultado é exploratório e não muda a seleção. O cofre e o teste neutro não foram usados.\n"
              "- Mesmo com temperatura 0, o LLM pode variar entre rodadas (`pipeline/v2/RESULTADOS-V2.md`).\n")


# ------------------------------------------------------------------------- grafo
class Estado(TypedDict, total=False):
    tarefa: str
    pendentes: list[dict]
    atual: dict | None
    predicoes: pd.DataFrame
    resultados: Annotated[list[dict], operator.add]
    digests: Annotated[dict, operator.or_]
    relatorio: str


def construir_grafo(pasta: Path, cache: Path, amostra: int | None, relatorios: int, novo_cliente: Callable[[str], object] | None = None,
                    embedder: Callable[[str, list[str]], np.ndarray] | None = None):
    novo_cliente = novo_cliente or (lambda m: ClienteLetras(m, cache))
    embedder = embedder or vetores_em_cache(cache)
    dados: dict[str, pd.DataFrame] = {}
    vetores: dict[str, np.ndarray] = {}

    def carregar(e: Estado) -> dict:
        pasta.mkdir(parents=True, exist_ok=True)
        print(f"=== {e['tarefa']}: {len(e['pendentes'])} combinacoes", flush=True)
        return {}

    def proximo(e: Estado) -> dict:
        return dict(atual=e["pendentes"][0] if e["pendentes"] else None, pendentes=e["pendentes"][1:])

    def rota(e: Estado) -> str:
        return "relatorio" if e["atual"] is None else ("extrair" if e["tarefa"] == "extracao" else "classificar")

    def classificar(e: Estado) -> dict:
        a = e["atual"]
        print(f"=== {a['modelo']} {a['estrategia']} {a['idioma']}", flush=True)
        if a["idioma"] not in dados:
            dados[a["idioma"]] = carregar_dev(a["idioma"])
        d = dados[a["idioma"]]
        if a["estrategia"] == "dinamico" and a["idioma"] not in vetores:
            vetores[a["idioma"]] = embedder(ENCODER[a["idioma"]], d.texto.tolist())   # antes do LLM, na CPU
        cliente = novo_cliente(a["modelo"])
        try:
            pred = classificar_itens(d, sortear(d, amostra), a["estrategia"], a["idioma"], cliente, vetores.get(a["idioma"]))
        finally:
            cliente.descarrega()
        return dict(predicoes=pred, digests={a["modelo"]: cliente.digest})

    def medir_no(e: Estado) -> dict:
        a = e["atual"]
        m = medir(e["predicoes"], a["modelo"], a["estrategia"], a["idioma"])
        nome = re.sub(r"[^a-z0-9.]+", "_", f"{a['modelo']}_{a['estrategia']}_{a['idioma']}".lower())
        e["predicoes"].to_csv(pasta / f"predicoes_{nome}.csv", index=False)
        print(f"=== {a['modelo']} {a['estrategia']} {a['idioma']}: F1 {m['f1']:.3f}, Garcia {_n(m['garcia_f1'])}, n {m['n']}", flush=True)
        return dict(resultados=[m])

    def extrair(e: Estado) -> dict:
        a = e["atual"]
        print(f"=== {a['modelo']} {a['idioma']}", flush=True)
        ids = pd.read_csv(PILOTO).id.head(relatorios).tolist()
        linhas = extrair_relatorios(a["modelo"], a["idioma"], ids, cache)
        pd.DataFrame(linhas).to_csv(pasta / f"extracao_{re.sub(r'[^a-z0-9.]+', '_', a['modelo'].lower())}_{a['idioma']}.csv", index=False)
        return dict(resultados=[resumir_extracao(linhas)], digests={a["modelo"]: linhas[0].get("digest", "")})

    def relatorio(e: Estado) -> dict:
        r = pd.DataFrame(e["resultados"]).drop(columns="matriz", errors="ignore")
        r.to_csv(pasta / "resultados.csv", index=False)
        md = escrever_relatorio(e["tarefa"], e["resultados"], OPCOES, e.get("digests", {}))
        (pasta / "RELATORIO.md").write_text(md)
        print(f"=== FIM: {pasta / 'RELATORIO.md'}", flush=True)
        return dict(relatorio=md)

    g = StateGraph(Estado)
    for nome, no in dict(carregar=carregar, proximo=proximo, classificar=classificar, medir=medir_no, extrair=extrair, relatorio=relatorio).items():
        g.add_node(nome, no)
    g.add_edge(START, "carregar")
    g.add_edge("carregar", "proximo")
    g.add_conditional_edges("proximo", rota, ["classificar", "extrair", "relatorio"])
    g.add_edge("classificar", "medir")
    g.add_edge("medir", "proximo")
    g.add_edge("extrair", "proximo")
    g.add_edge("relatorio", END)
    return g.compile()


def combinacoes(tarefa: str, modelos: list[str], estrategias: list[str], idiomas: list[str]) -> list[dict]:
    if tarefa == "extracao":
        return [dict(modelo=m, estrategia="", idioma=i) for m in modelos for i in idiomas]
    return [dict(modelo=m, estrategia=s, idioma=i) for m in modelos for s in estrategias for i in idiomas]


def rodar_testes(grafo, tarefa: str, pendentes: list[dict]) -> dict:
    return grafo.invoke(dict(tarefa=tarefa, pendentes=pendentes, resultados=[], digests={}), {"recursion_limit": 10 + 4 * len(pendentes)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Testes dos LLMs com LangGraph")
    ap.add_argument("tarefa", choices=["classificacao", "extracao"])
    ap.add_argument("--modelos", nargs="+", default=["qwen3:8b"], help="modelos instalados no Ollama")
    ap.add_argument("--estrategias", nargs="+", choices=["dinamico", "estatico"], default=["dinamico"])
    ap.add_argument("--idiomas", nargs="+", choices=["pt", "en"], default=["pt"])
    ap.add_argument("--amostra", type=int, help="so para conferir: quantos itens do desenvolvimento; sem isto, os 588")
    ap.add_argument("--relatorios", type=int, default=3, help="relatorios do piloto na extracao (ate 10)")
    a = ap.parse_args()
    pasta = SAIDA / f"{datetime.now():%Y%m%d-%H%M%S}-{a.tarefa}"
    grafo = construir_grafo(pasta, SAIDA / "cache", a.amostra, a.relatorios)
    rodar_testes(grafo, a.tarefa, combinacoes(a.tarefa, a.modelos, a.estrategias, a.idiomas))


if __name__ == "__main__":
    main()
