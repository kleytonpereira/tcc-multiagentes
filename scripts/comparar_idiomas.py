"""Teste pareado entre ingles e portugues, nas predicoes fora de dobra do desenvolvimento. Analise post hoc. Nao usa GPU."""
import json

import numpy as np
import pandas as pd

from tcc_pipeline.analista.base import CLASSES
from tcc_pipeline.analista.registro import FINAL, SELECAO
from tcc_pipeline.metricas import f1_macro, mcnemar_exato

CL = np.array(CLASSES, dtype=object)


def dif_ic(y, pa, pb, n=2000, seed=42):
    """IC95% bootstrap pareado de F1(a) - F1(b), sobre itens, como no protocolo."""
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(f1_macro(y[i], pa[i], CLASSES) - f1_macro(y[i], pb[i], CLASSES))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    t = pd.read_csv(FINAL / "treino.csv")
    dev = t[t.divisao == "dev"].reset_index(drop=True)
    res = {}
    for nome in ("e5_logreg", "tfidf_svm", "qwen3_dinamico"):
        en = pd.DataFrame(np.load(SELECAO / "oof_en" / f"{nome}.npy"), columns=CLASSES).assign(rid=dev.rid)
        pt = pd.read_csv(SELECAO / "oof_pt" / f"{nome}.csv")
        d = dev[["rid", "classe", "origem"]].merge(en, on="rid").merge(pt, on="rid", suffixes=("_en", "_pt"))
        assert len(d) == len(dev)
        y = d.classe.to_numpy(object)
        pe, pp = (CL[d[[f"{c}_{s}" for c in CLASSES]].to_numpy().argmax(1)] for s in ("en", "pt"))
        r = {}
        for rotulo, m in (("conjunto", np.ones(len(y), bool)), ("garcia_humano", d.origem == "garcia"), ("prata_voto", d.origem == "prata")):
            m = np.asarray(m)
            lo, hi = dif_ic(y[m], pe[m], pp[m])
            r[rotulo] = dict(n=int(m.sum()), f1_en=f1_macro(y[m], pe[m], CLASSES), f1_pt=f1_macro(y[m], pp[m], CLASSES), dif_lo=lo, dif_hi=hi, mcnemar=mcnemar_exato(y[m], pe[m], pp[m]))
            print(f"{nome:<15} {rotulo:<14} n {m.sum():>3}  en {r[rotulo]['f1_en']:.3f}  pt {r[rotulo]['f1_pt']:.3f}  dif [{lo:+.3f}; {hi:+.3f}]  McNemar p {r[rotulo]['mcnemar']['p']:.3f}")
        res[nome] = r
    (SELECAO / "comparacao_idiomas.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
