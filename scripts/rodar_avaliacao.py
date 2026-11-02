"""Avaliacao da E9: C0, C1 e C2 nos relatorios limpos fora do piloto, nos dois idiomas.

Primeiro roda as extracoes (GPU), depois os motores sobre os mesmos enunciados. Tudo fica em cache:
se a rodada parar, basta rodar de novo. Grava em experimentos/pipeline/avaliacao/.
"""
import json
import time
import traceback

import pandas as pd

from tcc_pipeline.analista.base import Predicao
from tcc_pipeline.analista.registro import MOTORES, carregar_motor
from tcc_pipeline.bloqueio import ListaBloqueio
from tcc_pipeline.config import carregar_config
from tcc_pipeline.corpus import DADOS, EXPERIMENTOS, LIMPOS, PILOTO
from tcc_pipeline.entrada import documentos_do_lote
from tcc_pipeline.execucao import montar_grafo, rodar
from tcc_pipeline.extrator.llm import ClienteOllama
from tcc_pipeline.guardrails.g3 import Perfil
from tcc_pipeline.saida import contar_eventos

SAIDA = EXPERIMENTOS / "pipeline" / "avaliacao"
CACHE = SAIDA / "cache_extracao"
IDIOMAS = ("en", "pt")


class MotorComCache:
    """C1 e C2 classificam os mesmos enunciados: o LLM nao precisa responder duas vezes."""

    def __init__(self, motor):
        self.motor, self.nome, self.versao, self.limiar = motor, motor.nome, motor.versao, motor.limiar
        self.memo: dict[str, Predicao] = {}

    def classificar(self, textos):
        novos = [t for t in dict.fromkeys(textos) if t not in self.memo]
        self.memo |= dict(zip(novos, self.motor.classificar(novos)))
        return [self.memo[t] for t in textos]


def linhas_de_risco(estado, base):
    return [base | dict(id=r.id, enunciado=r.enunciado, trechos=r.trechos, janelas=r.janelas, ancora_id=r.ancora_id, classe=r.classe,
                        probabilidades=r.probabilidades, confianca=r.confianca, revisao=r.revisao, motivos_revisao=r.motivos_revisao,
                        fundidos=r.fundidos, possiveis_duplicatas=r.possiveis_duplicatas) for r in estado.get("riscos_finais", [])]


def rodar_lote(cfg, cliente, bloqueio, perfil, ids, idioma, configuracao, nome_motor, motor):
    """Grava uma linha por documento e uma por risco. Com o arquivo pronto, nao roda de novo."""
    arq_doc, arq_risco = SAIDA / "documentos" / f"{idioma}_{configuracao}_{nome_motor}.csv", SAIDA / "riscos" / f"{idioma}_{configuracao}_{nome_motor}.jsonl"
    if arq_doc.exists():
        return
    grafo = montar_grafo(cfg, cliente, bloqueio, CACHE, motor, perfil, configuracao)
    docs, riscos = [], []
    t0 = time.time()
    for n, doc in enumerate(documentos_do_lote(ids), 1):
        base = dict(documento=doc.id, idioma=idioma, configuracao=configuracao, motor=nome_motor)
        t1 = time.time()
        try:
            s = rodar(grafo, doc, idioma)
            regs = s.get("registros_llm", [])
            docs.append(base | dict(erro="", recusado=bool(s.get("recusado")), palavras=len(doc.texto.split()), janelas=len(s.get("janelas", [])),
                                    chamadas=len(regs), segundos_llm=sum(r.duracao_s for r in regs), segundos=time.time() - t1,
                                    tokens_entrada=sum(r.tokens_entrada for r in regs), tokens_saida=sum(r.tokens_saida for r in regs),
                                    **(s.get("contagem") or {}), eventos=json.dumps(contar_eventos(s), ensure_ascii=False)))
            riscos += linhas_de_risco(s, base)
        except Exception as e:   # um relatorio com problema nao derruba a avaliacao; o erro entra no resultado
            docs.append(base | dict(erro=f"{type(e).__name__}: {str(e)[:300]}", recusado=False))
            print(f"  ERRO {doc.id}: {traceback.format_exc(limit=1)[:300]}", flush=True)
        if n % 25 == 0:
            print(f"  {idioma} {configuracao} {nome_motor} {n}/{len(ids)} {time.time() - t0:.0f}s, {len(riscos)} riscos", flush=True)
    arq_risco.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in riscos))
    pd.DataFrame(docs).to_csv(arq_doc, index=False)
    print(f"=== {idioma} {configuracao} {nome_motor}: {len(riscos)} riscos, {sum(bool(d['erro']) for d in docs)} erros, {time.time() - t0:.0f}s", flush=True)


def main():
    (SAIDA / "documentos").mkdir(parents=True, exist_ok=True)
    (SAIDA / "riscos").mkdir(exist_ok=True)
    fora = set(pd.read_csv(PILOTO).id)
    ids = [i for i in pd.read_csv(LIMPOS).id if i not in fora]
    assert len(ids) == 148, len(ids)
    cfg = carregar_config()
    bloqueio = ListaBloqueio.carregar()
    cliente = ClienteOllama(cfg.extrator.modelo)
    (SAIDA / "meta.json").write_text(json.dumps(dict(ids=ids, modelo=cfg.extrator.modelo, digest=cliente.digest, idiomas=IDIOMAS, parametros=cfg.model_dump()), indent=1))
    print(f"=== inicio: {len(ids)} relatorios", flush=True)
    # extracoes primeiro: a saida fica no cache, e os motores abaixo so leem
    for idioma in IDIOMAS:
        perfil = Perfil.carregar(DADOS / f"perfil_{idioma}.npz")
        base = carregar_motor(cfg.analista.motor, idioma)
        rodar_lote(cfg, cliente, bloqueio, perfil, ids, idioma, "C1", cfg.analista.motor, MotorComCache(base))
        rodar_lote(cfg, cliente, bloqueio, perfil, ids, idioma, "C0", "c0", None)
    cliente.descarrega()
    for idioma in IDIOMAS:
        perfil = Perfil.carregar(DADOS / f"perfil_{idioma}.npz")
        for nome in MOTORES[idioma]:
            motor = MotorComCache(carregar_motor(nome, idioma))
            for configuracao in ("C1", "C2"):
                rodar_lote(cfg, cliente, bloqueio, perfil, ids, idioma, configuracao, nome, motor)
        cliente.descarrega()
    print("=== FIM", flush=True)


if __name__ == "__main__":
    main()
