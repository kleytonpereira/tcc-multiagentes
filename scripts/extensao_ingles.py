"""Extensao em ingles (desvio 4 de selecao/RESULTADOS-SELECAO.md), com as mesmas divisoes da selecao.

Uso:  uv run python scripts/extensao_ingles.py limiares | cofre | selar
Nao refaz a selecao. Limiares sao fixados no desenvolvimento antes do cofre. So imprime agregados.
"""
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from tcc_pipeline.analista.base import CLASSES
from tcc_pipeline.analista.embeddings import E5, embeddings
from tcc_pipeline.analista.motores import MotorLLMDinamico, _proba_sklearn
from tcc_pipeline.analista.registro import ARQ_LIMIARES, FINAL, MOTORES, NOMES_SELECAO, SELECAO
from tcc_pipeline.corpus import carregar_itens
from tcc_pipeline.listas import _marcado
from tcc_pipeline.metricas import MIN_ITENS, META, curva, limiar_por_meta, mcnemar_exato, resumo

CL = np.array(CLASSES, dtype=object)
OOF = SELECAO / "oof_en"
ARQ_COFRE = SELECAO / "resultado_cofre_en.json"
ORDEM = MOTORES["en"]


def _lr():
    return LogisticRegression(class_weight="balanced", max_iter=3000)


def _busca(est, grade, X, y, g):
    return GridSearchCV(est, grade, cv=GroupKFold(3), scoring="f1_macro", n_jobs=2).fit(X, y, groups=g).best_estimator_


def treina_tfidf(x, y, g):
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced"))
    return _busca(pipe, {"linearsvc__C": [0.1, 1, 10]}, x, y, g)


def treina_e5(E, y, g):
    return _busca(_lr(), {"C": [0.1, 1, 10, 100]}, E, y, g)


def carrega():
    t = pd.read_csv(FINAL / "treino.csv")
    return dict(t=t, x=t.texto_en.astype(str).to_numpy(object), y=t.classe.to_numpy(object), g=t.grupo.to_numpy(),
                orig=t.origem.to_numpy(object), E=embeddings(E5, t.texto_en.astype(str).tolist()))


def prob(nome, D, tr, te_x, te_E):
    """Treina em `tr` e prediz. O Qwen3 nao treina: usa `tr` como fonte dos exemplos."""
    x, y, g, E = D["x"], D["y"], D["g"], D["E"]
    if nome == "tfidf_svm":
        return _proba_sklearn(treina_tfidf(x[tr], y[tr], g[tr]), te_x)
    if nome == "e5_logreg":
        return _proba_sklearn(treina_e5(E[tr], y[tr], g[tr]), te_E)
    m = MotorLLMDinamico("qwen3_dinamico", "qwen3:8b", x[tr].tolist(), y[tr].tolist(), E5, "en", None, E_treino=E[tr])
    saida = m.classificar_com_embeddings(list(te_x), te_E)
    return np.array([[p.probabilidades[c] for c in CLASSES] for p in saida])


def limiares():
    assert not ARQ_COFRE.exists(), "o cofre em ingles ja foi aberto: limiar tem de vir antes"
    D = carrega()
    t, x, y, E, orig = D["t"], D["x"], D["y"], D["E"], D["orig"]
    dev = np.flatnonzero(t.divisao == "dev")
    OOF.mkdir(exist_ok=True)
    res = {}
    for nome in ORDEM:
        arq = OOF / f"{nome}.npy"
        if arq.exists():
            P = np.load(arq)
        else:
            P = np.zeros((len(dev), 3))
            for d in sorted(set(t.dobra[dev])):
                te = dev[t.dobra.to_numpy()[dev] == d]
                tr = np.setdiff1d(dev, te)
                assert not set(D["g"][tr]) & set(D["g"][te])
                P[np.searchsorted(dev, te)] = prob(nome, D, tr, x[te], E[te])
                print(f"  {nome} dobra {d}", flush=True)
            np.save(arq, P)
        p, conf = CL[P.argmax(1)], P.max(1)
        ok = p == y[dev]
        lim = limiar_por_meta(conf, ok)
        ga = orig[dev] == "garcia"
        res[NOMES_SELECAO[nome]] = dict(limiar=lim, curva=curva(conf, ok, orig[dev]), desenvolvimento=resumo(y[dev], p, CLASSES),
                                        garcia=resumo(y[dev][ga], p[ga], CLASSES))
        r = res[NOMES_SELECAO[nome]]
        print(f"{nome:<16} F1 {r['desenvolvimento']['f1']:.3f} [{r['desenvolvimento']['f1_lo']:.3f}; {r['desenvolvimento']['f1_hi']:.3f}]  "
              f"Garcia {r['garcia']['f1']:.3f}  limiar {lim}", flush=True)
    ARQ_LIMIARES["en"].write_text(json.dumps(dict(meta=META, min_itens=MIN_ITENS, motores=res), ensure_ascii=False, indent=1))
    print("sha256", hashlib.sha256(ARQ_LIMIARES["en"].read_bytes()).hexdigest())


def cofre():
    assert ARQ_LIMIARES["en"].exists(), "fixe os limiares antes"
    assert not ARQ_COFRE.exists(), "o cofre em ingles ja foi aberto"
    L = json.loads(ARQ_LIMIARES["en"].read_text())["motores"]
    D = carrega()
    t, x, y, E, orig = D["t"], D["x"], D["y"], D["E"], D["orig"]
    tr, te = np.flatnonzero(t.divisao == "dev"), np.flatnonzero(t.divisao == "cofre")
    res, preds = {}, {}
    for nome in ORDEM:
        P = prob(nome, D, tr, x[te], E[te])
        p, conf = CL[P.argmax(1)], P.max(1)
        ok, lim, ga = p == y[te], L[NOMES_SELECAO[nome]]["limiar"], orig[te] == "garcia"
        preds[nome] = p
        res[nome] = dict(conjunto=resumo(y[te], p, CLASSES), garcia_humano=resumo(y[te][ga], p[ga], CLASSES),
                         prata_voto=resumo(y[te][~ga], p[~ga], CLASSES), limiar_fixado=lim, curva=curva(conf, ok, orig[te]))
        if lim is not None:
            m = conf >= lim
            res[nome]["no_limiar"] = dict(n=int(m.sum()), sem_revisao=float(m.mean()), concordancia=float(ok[m].mean()) if m.any() else None)
        print(f"{nome:<16} F1 {res[nome]['conjunto']['f1']:.3f} Garcia {res[nome]['garcia_humano']['f1']:.3f} no limiar {res[nome].get('no_limiar')}", flush=True)
    res["mcnemar_contra_e5"] = {n: mcnemar_exato(y[te], preds["e5_logreg"], preds[n]) for n in ORDEM if n != "e5_logreg"}
    ARQ_COFRE.write_text(json.dumps(res, ensure_ascii=False, indent=1))


def selar():
    assert ARQ_COFRE.exists(), "abra o cofre em ingles antes"
    D = carrega()
    x, y, g, E = D["x"], D["y"], D["g"], D["E"]
    it = carregar_itens()
    teste = it.loc[_marcado(it.teste), ["rid", "en"]].dropna()
    tx = teste.en.astype(str).to_numpy(object)
    tE = embeddings(E5, tx.tolist())
    todos = np.arange(len(y))
    for nome in ORDEM:
        pasta = FINAL / "en" / nome
        pasta.mkdir(parents=True, exist_ok=True)
        if nome == "tfidf_svm":
            m = treina_tfidf(x, y, g); joblib.dump(m, pasta / "classificador.joblib"); P = _proba_sklearn(m, tx)
        elif nome == "e5_logreg":
            m = treina_e5(E, y, g); joblib.dump(m, pasta / "classificador.joblib"); P = _proba_sklearn(m, tE)
        else:
            P = prob(nome, D, todos, tx, tE)
        arq = pasta / "predicoes_teste_neutro_SELADO.csv"
        pd.DataFrame({"rid": teste.rid.to_numpy(), "classe": CL[P.argmax(1)], "confianca": P.max(1)}).to_csv(arq, index=False)
        h = hashlib.sha256(arq.read_bytes()).hexdigest()
        (pasta / "SELO.txt").write_text(f"{h}  {arq.name}\nmodelo: {nome} (ingles)\nn_treino: {len(y)}\nNao abrir antes de uma eventual rotulagem humana.\n")
        print(f"selado: {nome} em ingles | {len(tx)} predicoes (nao exibidas)", flush=True)


if __name__ == "__main__":
    dict(limiares=limiares, cofre=cofre, selar=selar)[sys.argv[1]]()
