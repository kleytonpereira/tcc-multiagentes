"""Sensibilidade da extracao: 30 relatorios sorteados, com temperatura 0,3 e duas seeds, contra a rodada-base.

Mede quanto o resultado muda, nao se esta certo. Com temperatura 0 a resposta se repete, entao a variacao vem daqui.
"""
import json

import numpy as np
import pandas as pd

from tcc_pipeline.bloqueio import ListaBloqueio
from tcc_pipeline.config import carregar_config
from tcc_pipeline.corpus import EXPERIMENTOS
from tcc_pipeline.entrada import documentos_do_lote
from tcc_pipeline.execucao import montar_grafo, rodar
from tcc_pipeline.extrator.llm import ClienteOllama

AVAL = EXPERIMENTOS / "pipeline" / "avaliacao"
SAIDA = AVAL / "estabilidade"
VARIANTES = {"base": (0, 42), "t03_s1": (.3, 1001), "t03_s2": (.3, 1002)}


def main():
    SAIDA.mkdir(exist_ok=True)
    ids = json.loads((AVAL / "meta.json").read_text())["ids"]
    amostra = sorted(np.random.default_rng(42).choice(ids, 30, replace=False).tolist())
    (SAIDA / "amostra.json").write_text(json.dumps(amostra))
    bloqueio = ListaBloqueio.carregar()
    linhas = []
    for idioma in ("en", "pt"):
        for nome, (temperatura, seed) in VARIANTES.items():
            cfg = carregar_config()
            cfg.extrator.temperatura, cfg.extrator.seed = temperatura, seed
            cliente = ClienteOllama(cfg.extrator.modelo)
            # a base le o cache da avaliacao, sem chamar o LLM de novo
            cache = AVAL / "cache_extracao" if nome == "base" else SAIDA / "cache"
            grafo = montar_grafo(cfg, cliente, bloqueio, cache)
            for n, doc in enumerate(documentos_do_lote(amostra), 1):
                s = rodar(grafo, doc, idioma)
                fora = [int(e.detalhe.split()[-1]) for e in s["eventos"] if e.regra == "janela_fora_de_escopo"]
                linhas.append(dict(idioma=idioma, variante=nome, documento=doc.id, riscos=len(s["riscos_extraidos"]), janelas=len(s["janelas"]), fora=fora,
                                   trechos=[t for r in s["riscos_extraidos"] for t in r.trechos]))
            print(f"=== estabilidade {idioma} {nome}: {sum(l['riscos'] for l in linhas[-len(amostra):])} riscos", flush=True)
            cliente.descarrega()
    pd.DataFrame(linhas).to_json(SAIDA / "resultados.jsonl", orient="records", lines=True, force_ascii=False)
    print("=== estabilidade FIM", flush=True)


if __name__ == "__main__":
    main()
