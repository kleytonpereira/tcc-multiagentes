"""V2, teste pequeno de utilidade: prompts A e B em 10 dos 30 relatorios da estabilidade, comparados a V1. Usa a GPU. Ver pipeline/v2/PLANO-V2.md."""
import json

import pandas as pd

from tcc_pipeline.bloqueio import ListaBloqueio
from tcc_pipeline.config import carregar_config
from tcc_pipeline.corpus import EXPERIMENTOS
from tcc_pipeline.entrada import documentos_do_lote
from tcc_pipeline.execucao import montar_grafo, rodar
from tcc_pipeline.extrator.llm import ClienteOllama
from tcc_pipeline.extrator.prompt import PIPELINE
from tcc_pipeline.extrator.prompt_v2 import MODOS_V2

AVAL = EXPERIMENTOS / "pipeline" / "avaliacao"
SAIDA = EXPERIMENTOS / "pipeline" / "v2"


def main():
    SAIDA.mkdir(exist_ok=True)
    ids = json.loads((AVAL / "estabilidade" / "amostra.json").read_text())[:10]
    cfg = carregar_config()
    cliente = ClienteOllama(cfg.extrator.modelo, cfg.guardrails.tempo_maximo_chamada_s)
    bloqueio = ListaBloqueio.carregar()
    linhas = []
    variantes = [("v1", PIPELINE, AVAL / "cache_extracao")] + [(k, m, SAIDA / "cache") for k, m in MODOS_V2.items()]
    for idioma in ("en", "pt"):
        for nome, modo, cache in variantes:
            grafo = montar_grafo(cfg, cliente, bloqueio, cache, modo_extrator=modo)
            for doc in documentos_do_lote(ids):
                s = rodar(grafo, doc, idioma)
                regras = [e.regra for e in s["eventos"]]
                linhas.append(dict(idioma=idioma, variante=nome, documento=doc.id, janelas=len(s["janelas"]), riscos=len(s["riscos_extraidos"]), brutos=len(s["riscos_brutos"]),
                                   json_invalido=regras.count("json_invalido"), perdidas=regras.count("json_invalido_final"), nao_encontrados=regras.count("trecho_nao_encontrado"),
                                   fora=regras.count("janela_fora_de_escopo"), segundos=sum(r.duracao_s for r in s["registros_llm"]),
                                   enunciados=[r.enunciado for r in s["riscos_extraidos"]], trechos=[" ".join(r.trechos) for r in s["riscos_extraidos"]]))
            g = [l for l in linhas if l["idioma"] == idioma and l["variante"] == nome]
            print(f"=== v2 {idioma} {nome}: {sum(l['riscos'] for l in g)} riscos, {sum(l['riscos'] > 0 for l in g)} relatorios com risco", flush=True)
    cliente.descarrega()
    pd.DataFrame(linhas).to_json(SAIDA / "utilidade.jsonl", orient="records", lines=True, force_ascii=False)
    print("=== v2 utilidade FIM", flush=True)


if __name__ == "__main__":
    main()
