"""Piloto da E5: 2 modelos x com e sem ancoras nos 10 relatorios sorteados, em ingles.

Grava em experimentos/pipeline/piloto/. Com o resultado de uma rodada ja gravado, ela nao roda de novo.
"""
import hashlib
import json
import time

import ollama
import pandas as pd

from tcc_pipeline.bloqueio import ListaBloqueio
from tcc_pipeline.config import carregar_config
from tcc_pipeline.corpus import EXPERIMENTOS, PILOTO
from tcc_pipeline.entrada import documentos_do_lote
from tcc_pipeline.esquema import Janela
from tcc_pipeline.execucao import montar_grafo, rodar
from tcc_pipeline.extrator.llm import ClienteOllama
from tcc_pipeline.extrator.prompt import carregar_ancoras, montar_prompt
from tcc_pipeline.piloto import Rodada, decidir

SAIDA = EXPERIMENTOS / "pipeline" / "piloto"
IDIOMA = "en"
RODADAS = [("qwen3:8b", True), ("qwen3:4b", True), ("qwen3:8b", False), ("qwen3:4b", False)]


def fracao_vram() -> float:
    em_uso = ollama.ps().models
    return min((m.size_vram / m.size for m in em_uso), default=1.0)


def rodar_rodada(modelo: str, ancoras: bool, ids: list, bloqueio: ListaBloqueio) -> Rodada:
    arq = SAIDA / f"rodada_{modelo.replace(':', '')}_{'com' if ancoras else 'sem'}_ancoras.json"
    if arq.exists():
        return Rodada(**json.loads(arq.read_text())["resumo_rodada"])
    cfg = carregar_config()
    cfg.extrator.modelo, cfg.extrator.usar_ancoras = modelo, ancoras
    r = Rodada(modelo=modelo, ancoras=ancoras)
    cliente = ClienteOllama(modelo)
    grafo = montar_grafo(cfg, cliente, bloqueio)
    docs = []
    t0 = time.time()
    try:
        for n, doc in enumerate(documentos_do_lote(ids), 1):
            s = rodar(grafo, doc, IDIOMA)
            assert not s.get("recusado"), f"{doc.id} recusado no G1"
            regras = [e.regra for e in s["eventos"]]
            janelas_invalidas = {e.detalhe.split(",")[0] for e in s["eventos"] if e.regra == "json_invalido"}
            r.documentos += 1
            r.janelas += len(s["janelas"])
            r.janelas_json_invalido += len(janelas_invalidas)
            r.janelas_perdidas += regras.count("json_invalido_final")
            r.janelas_fora_de_escopo += regras.count("janela_fora_de_escopo")
            r.documentos_sem_risco += not s["riscos_extraidos"]
            r.brutos += len(s["riscos_brutos"])
            r.aprovados += len(s["riscos_extraidos"])
            r.trechos_nao_encontrados += regras.count("trecho_nao_encontrado")
            r.tokens_entrada_max = max([r.tokens_entrada_max] + [x.tokens_entrada for x in s["registros_llm"]])
            r.menor_fracao_vram = min(r.menor_fracao_vram, fracao_vram())
            docs.append(dict(id=doc.id, riscos=[x.model_dump() for x in s["riscos_extraidos"]],
                             eventos=[e.model_dump() for e in s["eventos"]], registros=[x.model_dump() for x in s["registros_llm"]]))
            print(f"  {modelo} ancoras={ancoras} {n}/{len(ids)} {doc.id}: {len(s['riscos_brutos'])} brutos, "
                  f"{len(s['riscos_extraidos'])} aprovados, {time.time() - t0:.0f}s", flush=True)
    except Exception as e:   # falta de memoria entra na regra de decisao, em vez de derrubar o piloto
        r.erro = f"{type(e).__name__}: {str(e)[:300]}"
        print("  ERRO", r.erro, flush=True)
    finally:
        r.segundos = time.time() - t0
        cliente.descarrega()
    if not r.erro:
        arq.write_text(json.dumps(dict(resumo_rodada={k: v for k, v in r.__dict__.items()}, documentos=docs), ensure_ascii=False, indent=1))
    return r


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(PILOTO).id.tolist()
    anc = carregar_ancoras()
    vazio = Janela(documento_id="", indice=0, inicio=0, fim=0, texto="")
    prompt = hashlib.sha256((montar_prompt(vazio, "en", anc)[0] + montar_prompt(vazio, "pt", anc)[0]).encode()).hexdigest()
    bloqueio = ListaBloqueio.carregar()
    res = {(m, a): rodar_rodada(m, a, ids, bloqueio) for m, a in RODADAS}
    d = decidir(res["qwen3:8b", True], res["qwen3:4b", True], res["qwen3:8b", False])
    (SAIDA / "resultado_piloto.json").write_text(json.dumps(dict(
        ids=ids, idioma=IDIOMA, sha256_prompt=prompt, decisao=d,
        rodadas=[r.resumo() for r in res.values()]), ensure_ascii=False, indent=1))
    print(json.dumps(d, ensure_ascii=False))
    print("FIM")


if __name__ == "__main__":
    main()
