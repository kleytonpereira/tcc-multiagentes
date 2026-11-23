"""V2: classifica so a causa e mede o consenso entre motores, nos enunciados salvos da V1. So CPU; o Qwen3 fica de fora.

Descreve concordancia e distribuicao. Quem diz se melhorou e a coluna de classe da auditoria.
"""
import itertools
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from tcc_pipeline.analista.causa import MotorSoCausa, parte_causa
from tcc_pipeline.analista.registro import carregar_motor
from tcc_pipeline.corpus import EXPERIMENTOS

AVAL = EXPERIMENTOS / "pipeline" / "avaliacao"
SAIDA = EXPERIMENTOS / "pipeline" / "v2"
MOTORES = {"en": ["e5_logreg", "tfidf_svm"], "pt": ["e5_logreg", "serafim335_logreg", "tfidf_svm"]}


def main():
    SAIDA.mkdir(exist_ok=True)
    tabela, kappas, linhas = [], [], []
    for idioma, nomes in MOTORES.items():
        r = [json.loads(l) for l in (AVAL / "riscos" / f"{idioma}_C1_e5_logreg.jsonl").read_text().splitlines()]
        textos = [x["enunciado"] for x in r]
        cortados = sum(parte_causa(t) != t for t in textos)
        pred = {}
        for nome in nomes:
            m = carregar_motor(nome, idioma)
            pred[nome, "inteiro"] = [p.classe for p in m.classificar(textos)]
            pred[nome, "causa"] = [p.classe for p in MotorSoCausa(m).classificar(textos)]
        for (nome, modo), classes in pred.items():
            tabela.append(dict(idioma=idioma, motor=nome, entrada=modo, n=len(classes), molde_reconhecido=cortados / len(textos),
                               **pd.Series(classes).value_counts(normalize=True).round(3).to_dict()))
        for modo in ("inteiro", "causa"):
            for a, b in itertools.combinations(nomes, 2):
                kappas.append(dict(idioma=idioma, motor_a=a, motor_b=b, entrada=modo, concordancia=sum(x == y for x, y in zip(pred[a, modo], pred[b, modo])) / len(textos),
                                   kappa=cohen_kappa_score(pred[a, modo], pred[b, modo])))
            consenso = [len({pred[n, modo][i] for n in nomes}) == 1 for i in range(len(textos))]
            kappas.append(dict(idioma=idioma, motor_a="todos", motor_b="consenso", entrada=modo, concordancia=sum(consenso) / len(textos), kappa=None))
        for i, x in enumerate(r):
            linhas.append(dict(documento=x["documento"], idioma=idioma, enunciado=x["enunciado"], **{f"{n}_{m}": pred[n, m][i] for n in nomes for m in ("inteiro", "causa")}))
    pd.DataFrame(tabela).fillna(0).to_csv(SAIDA / "causa_distribuicao.csv", index=False)
    pd.DataFrame(kappas).to_csv(SAIDA / "causa_concordancia.csv", index=False)
    pd.DataFrame(linhas).to_json(SAIDA / "predicoes_causa.jsonl", orient="records", lines=True, force_ascii=False)
    print(pd.DataFrame(tabela).fillna(0).round(3).to_string(index=False))
    print(pd.DataFrame(kappas).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
