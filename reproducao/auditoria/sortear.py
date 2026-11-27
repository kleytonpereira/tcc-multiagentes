"""Sorteia a amostra de 100 riscos da auditoria humana (Seção 4.5 do TCC).

O quadro é a saída do sistema completo no caminho em inglês, com o e5 no Analista
(pipeline/avaliacao/riscos/en_C2_e5_logreg.jsonl, na pasta dos experimentos). O sorteio é
estratificado por relatório, com cota proporcional ao número de riscos de cada um, arredondada pelos
maiores restos; dentro de cada relatório, os riscos saem sem reposição, e a ordem final é embaralhada.
Sementes: 2026112601 (cotas e itens) e 2026112602 (ordem).

Grava auditoria/chave_NAO_ABRIR.csv na pasta dos experimentos: o relatório, o risco e a classe dada
pelo sistema em cada linha da planilha cega. Quem julga não abre a chave; ela só é usada na análise.

Uso: TCC_EXPERIMENTOS=... uv run --no-sync python reproducao/auditoria/sortear.py [--saida ARQUIVO]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tcc_pipeline.corpus import EXPERIMENTOS

QUADRO = EXPERIMENTOS / "pipeline" / "avaliacao" / "riscos" / "en_C2_e5_logreg.jsonl"
SEMENTE_ITENS, SEMENTE_ORDEM, TAMANHO = 2026112601, 2026112602, 100


def sortear():
    with QUADRO.open(encoding="utf-8") as f:
        riscos = [json.loads(linha) for linha in f]
    rng = np.random.default_rng(SEMENTE_ITENS)
    por_relatorio = collections.defaultdict(list)
    for r in riscos:
        por_relatorio[r["documento"]].append(r)
    relatorios = sorted(por_relatorio)
    cota_exata = {d: TAMANHO * len(por_relatorio[d]) / len(riscos) for d in relatorios}
    cota = {d: int(np.floor(cota_exata[d])) for d in relatorios}
    faltam = TAMANHO - sum(cota.values())
    for d in sorted(relatorios, key=lambda d: (-(cota_exata[d] - cota[d]), rng.random()))[:faltam]:
        cota[d] += 1
    amostra = []
    for d in relatorios:
        escolhidos = rng.choice(len(por_relatorio[d]), size=cota[d], replace=False) if cota[d] else []
        amostra += [por_relatorio[d][i] for i in sorted(escolhidos)]
    assert len(amostra) == TAMANHO
    amostra = [amostra[i] for i in np.random.default_rng(SEMENTE_ORDEM).permutation(TAMANHO)]
    print(f"quadro: {len(riscos)} riscos de {len(relatorios)} relatórios; amostra: {TAMANHO} riscos de "
          f"{sum(1 for d in relatorios if cota[d])} relatórios, no máximo {max(cota.values())} por relatório")
    return amostra


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--saida", default=str(EXPERIMENTOS / "auditoria" / "chave_NAO_ABRIR.csv"))
    args = p.parse_args()
    chave = pd.DataFrame([dict(n=n, documento=r["documento"], id=r["id"], ancora_id=r.get("ancora_id"),
                               classe=r["classe"], confianca=r["confianca"], revisao=r["revisao"])
                          for n, r in enumerate(sortear(), 1)])
    Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
    chave.to_csv(args.saida, index=False)
    print(f"chave: {args.saida}")


if __name__ == "__main__":
    main()
