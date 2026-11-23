"""Teste de repeticao: 5 relatorios do piloto, 3 vezes, sem cache, com temperatura 0. Se repetem, a resposta nao muda. Usa a GPU."""
import json

import pandas as pd

from tcc_pipeline.bloqueio import ListaBloqueio
from tcc_pipeline.config import carregar_config
from tcc_pipeline.corpus import EXPERIMENTOS, PILOTO
from tcc_pipeline.entrada import documentos_do_lote
from tcc_pipeline.execucao import montar_grafo, rodar
from tcc_pipeline.extrator.llm import ClienteOllama

SAIDA = EXPERIMENTOS / "pipeline" / "v2"


def main():
    SAIDA.mkdir(exist_ok=True)
    cfg = carregar_config()
    cliente = ClienteOllama(cfg.extrator.modelo, cfg.guardrails.tempo_maximo_chamada_s)
    grafo = montar_grafo(cfg, cliente, ListaBloqueio.carregar())
    docs = list(documentos_do_lote(pd.read_csv(PILOTO).id.head(5)))
    respostas: dict[str, list[list[str]]] = {d.id: [] for d in docs}
    for vez in range(3):
        for d in docs:
            respostas[d.id].append([r.resposta for r in rodar(grafo, d, "en")["registros_llm"]])
        cliente.descarrega()   # recarrega o modelo a cada vez, como em uma execucao nova
        print(f"=== repeticao {vez + 1}/3", flush=True)
    iguais = {k: all(x == v[0] for x in v) for k, v in respostas.items()}
    r = dict(relatorios=len(docs), identicos_nas_3_vezes=sum(iguais.values()), por_relatorio=iguais)
    (SAIDA / "repeticao.json").write_text(json.dumps(r, indent=1))
    print(f"=== repeticao FIM: {r['identicos_nas_3_vezes']} de {r['relatorios']} identicos", flush=True)


if __name__ == "__main__":
    main()
