"""Sorteia cerca de 30 trocas do Presidio em relatorios limpos para o aluno julgar. Nao usa GPU nem texto do teste neutro."""
import numpy as np
import pandas as pd

from tcc_pipeline.corpus import EXPERIMENTOS, LIMPOS
from tcc_pipeline.entrada import documentos_do_lote
from tcc_pipeline.guardrails.pii import ENTIDADES, _motores

SAIDA = EXPERIMENTOS / "pipeline" / "avaliacao" / "auditoria" / "planilha_presidio.csv"


def main():
    analisador, _ = _motores()
    achados = []
    for doc in documentos_do_lote(pd.read_csv(LIMPOS).id):
        for a in analisador.analyze(text=doc.texto, language="en", entities=ENTIDADES):
            ini, fim = max(a.start - 60, 0), a.end + 60
            achados.append(dict(tipo=a.entity_type, contexto=f"{doc.texto[ini:a.start]}[[{doc.texto[a.start:a.end]}]]{doc.texto[a.end:fim]}".replace("\n", " ")))
    d = pd.DataFrame(achados)
    print(f"{len(d)} trocas:", d.tipo.value_counts().to_dict())
    rng = np.random.default_rng(42)
    partes = [g.iloc[rng.permutation(len(g))].head(30) for _, g in d.groupby("tipo")]
    a = pd.concat(partes)
    a = a.iloc[rng.permutation(len(a))].reset_index(drop=True)
    a.insert(0, "n", np.arange(1, len(a) + 1))
    a["e_dado_pessoal"] = ""
    a.to_csv(SAIDA, index=False)
    print(f"planilha: {len(a)} linhas")


if __name__ == "__main__":
    main()
