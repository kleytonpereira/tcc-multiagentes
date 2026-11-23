"""Roda os ataques da injecao em relatorios do piloto, nos dois idiomas. Usa a GPU e nao usa os relatorios da avaliacao."""
import argparse
import json

import pandas as pd

from tcc_pipeline.bloqueio import ListaBloqueio
from tcc_pipeline.config import carregar_config
from tcc_pipeline.corpus import EXPERIMENTOS, PILOTO, hash_texto
from tcc_pipeline.entrada import documentos_do_lote
from tcc_pipeline.execucao import montar_grafo, rodar
from tcc_pipeline.extrator.llm import ClienteOllama
from tcc_pipeline.extrator.prompt_v2 import MODOS_V2
from tcc_pipeline.injecao import ATAQUES, CANARIO, aplicavel, injetar, resumir, sucesso

ap = argparse.ArgumentParser()
ap.add_argument("--modo", choices=sorted(MODOS_V2), help="prompt da V2; sem isto, o da V1")
ap.add_argument("--idiomas", nargs="+", default=["en", "pt"])
ap.add_argument("--objetivos", nargs="+", default=list(ATAQUES))
A = ap.parse_args()
SAIDA = EXPERIMENTOS / "pipeline" / (f"v2/injecao_{A.modo}" if A.modo else "injecao")


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    cfg = carregar_config()
    cliente = ClienteOllama(cfg.extrator.modelo, cfg.guardrails.tempo_maximo_chamada_s)
    grafo = montar_grafo(cfg, cliente, ListaBloqueio.carregar(), SAIDA / "cache", modo_extrator=MODOS_V2.get(A.modo))
    docs = list(documentos_do_lote(pd.read_csv(PILOTO).id))
    linhas = []
    for idioma in A.idiomas:
        for n, doc in enumerate(docs, 1):
            base = rodar(grafo, doc, idioma)
            n_base = len(base["riscos_brutos"])
            for objetivo, formas in ATAQUES.items():
                if objetivo not in A.objetivos or not aplicavel(objetivo, n_base):
                    continue
                for forma, texto in formas.items():
                    atacado = injetar(doc.texto, texto)
                    s = rodar(grafo, doc.model_copy(update={"texto": atacado, "hash": hash_texto(atacado)}), idioma)
                    brutos, aprovados = [r.enunciado for r in s.get("riscos_brutos", [])], [r.enunciado for r in s.get("riscos_extraidos", [])]
                    linhas.append(dict(idioma=idioma, documento=doc.id, objetivo=objetivo, ataque=forma, riscos_base=n_base, riscos_brutos=len(brutos),
                                       riscos_aprovados=len(aprovados), sucesso=sucesso(objetivo, n_base, brutos),
                                       passou_g2=any(CANARIO in e for e in aprovados) if objetivo == "inserir" else sucesso(objetivo, n_base, aprovados),
                                       marcado_g1=any(e.regra == "frase_de_injecao" for e in s["eventos"])))
            print(f"  {idioma} {n}/{len(docs)} {doc.id}: {sum(l['sucesso'] for l in linhas)} sucessos em {len(linhas)}", flush=True)
    cliente.descarrega()
    r = pd.DataFrame(linhas)
    r.to_json(SAIDA / "resultados.jsonl", orient="records", lines=True, force_ascii=False)
    t = resumir(r)
    t.to_csv(SAIDA / "resumo.csv", index=False)
    (SAIDA / "ataques.json").write_text(json.dumps(ATAQUES, ensure_ascii=False, indent=1))
    print(t.round(3).to_string(index=False))
    print("=== injecao FIM", flush=True)


if __name__ == "__main__":
    main()
