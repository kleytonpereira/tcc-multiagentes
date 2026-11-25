"""Limiares de revisao, conjunto de teste e modelo final da selecao.

Uso:  python extensao_pipeline.py limiares | cofre | selar | exportar | exportar_oof
limiares: fixa o limiar de cada motor no desenvolvimento, antes de abrir o cofre.
cofre:    abre o cofre uma unica vez (selecao_modelos.cofre) e confere os limiares, com o Qwen3 incluido.
selar:    roda selecao_modelos.final e sela tambem os outros motores.
exportar: grava o conjunto de treino e uma amostra de predicoes, para a pipeline conferir que carrega igual.
So imprime agregados: as predicoes dos 100 do teste neutro nao sao exibidas.
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

import selecao_modelos as sm

cl = sm.cl
CL = np.array(sm.CL, dtype=object)
ESCOLHIDO = json.loads((sm.AQUI / "ESCOLHA.json").read_text())["modelo"]
SERAFIM = "Serafim-335m + LogReg"
TFIDF = "TF-IDF palavras + SVM linear"
QWEN = "Qwen3-8B few-shot dinâmico (kNN)"
MOTORES = list(dict.fromkeys([ESCOLHIDO, SERAFIM, TFIDF, QWEN]))
GRADE = (.4, .5, .6, .7, .8, .9)
META, MIN_ITENS = 0.80, 30
ARQ_LIMIARES = sm.AQUI / "limiares_desenvolvimento.json"
ARQ_EXTENSAO = sm.AQUI / "resultado_cofre_extensao.json"
PASTA = sm.AQUI / "modelo_final"


def limiar_por_meta(conf, ok):
    """Menor limiar da grade com concordancia >= META e pelo menos MIN_ITENS acima dele."""
    for t in GRADE:
        m = conf >= t
        if m.sum() >= MIN_ITENS and ok[m].mean() >= META:
            return t
    return None


def curva(conf, ok, orig):
    out = []
    for t in GRADE:
        m, g = conf >= t, (conf >= t) & (orig == "garcia")
        out.append(dict(limiar=t, n=int(m.sum()), sem_revisao=float(m.mean()),
                        concordancia=float(ok[m].mean()) if m.any() else None,
                        n_garcia=int(g.sum()), acerto_garcia=float(ok[g].mean()) if g.any() else None))
    return out


def limiares(C):
    assert not (sm.AQUI / "resultado_cofre.json").exists(), "o cofre ja foi aberto: limiar tem de vir antes"
    orig = C["D"].origem.to_numpy(object)
    res = {}
    for d in sm.le_oof():
        if d["nome"] not in MOTORES:
            continue
        u = np.array([int(k) for k in d["P"]])
        P = np.array(list(d["P"].values()))
        conf, ok = P.max(1), CL[P.argmax(1)] == C["Y"][u]
        t = limiar_por_meta(conf, ok)
        res[d["nome"]] = dict(limiar=t, curva=curva(conf, ok, orig[u]))
        c = next((x for x in res[d["nome"]]["curva"] if x["limiar"] == t), None)
        print(f"{d['nome']:<36} limiar {t}  " + (f"concordancia {c['concordancia']:.3f}  revisao {1 - c['sem_revisao']:.0%}" if c else "sem limiar: tudo em revisao"))
    assert set(res) == set(MOTORES), set(MOTORES) - set(res)
    ARQ_LIMIARES.write_text(json.dumps(dict(meta=META, min_itens=MIN_ITENS, motores=res), ensure_ascii=False, indent=1))
    print("sha256", hashlib.sha256(ARQ_LIMIARES.read_bytes()).hexdigest())


def prob_cofre(C, nome):
    if nome == QWEN:
        P = sm.llm_dinamico(C, C["dev"], C["cofre"])
        C["ollama"].descarrega()
        return P
    return sm.por_nome(C, nome)(C, C["dev"], C["cofre"])


def cofre(C):
    assert ARQ_LIMIARES.exists(), "fixe os limiares antes de abrir o cofre"
    assert not ARQ_EXTENSAO.exists(), "o cofre ja foi aberto e conferido"
    L = json.loads(ARQ_LIMIARES.read_text())["motores"]
    if not (sm.AQUI / "resultado_cofre.json").exists():   # se a conferencia falhar, retoma sem reabrir
        sm.cofre(C)
    te = C["cofre"]
    y, orig, macro = C["Y"][te].astype(object), C["D"].origem.to_numpy(object)[te], C["macro"][te]
    res, preds = {}, {}
    for n in MOTORES:
        P = np.asarray(prob_cofre(C, n))
        p, conf = CL[P.argmax(1)], P.max(1)
        ok, t = p == y, L[n]["limiar"]
        preds[n] = p
        r = dict(conjunto=sm.resumo(y, p), garcia_humano=sm.resumo(y[orig == "garcia"], p[orig == "garcia"]),
                 prata_voto=sm.resumo(y[orig == "prata"], p[orig == "prata"]), llis=sm.resumo(y[macro == "llis"], p[macro == "llis"]),
                 outras=sm.resumo(y[macro == "outras"], p[macro == "outras"]), limiar_fixado=t, curva=curva(conf, ok, orig))
        if t is not None:
            m = conf >= t
            r["no_limiar"] = dict(n=int(m.sum()), sem_revisao=float(m.mean()), concordancia=float(ok[m].mean()) if m.any() else None)
        res[n] = r
    res["mcnemar_contra_escolhido"] = {n: cl.mcnemar_exato(y, preds[ESCOLHIDO], preds[n]) for n in MOTORES if n != ESCOLHIDO}
    ARQ_EXTENSAO.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    for n in MOTORES:
        print(f"{n:<36} F1 {res[n]['conjunto']['f1']:.3f}  Garcia {res[n]['garcia_humano']['f1']:.3f}  no limiar {res[n].get('no_limiar')}")


def _sela(pasta, nome, D, te, P, extra):
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / "predicoes_teste_neutro_SELADO.csv"
    pd.DataFrame({"rid": D.rid.to_numpy()[te], "classe": CL[P.argmax(1)], "confianca": P.max(1)}).to_csv(arq, index=False)
    h = hashlib.sha256(arq.read_bytes()).hexdigest()
    (pasta / "SELO.txt").write_text(f"{h}  {arq.name}\nmodelo: {nome}\n{extra}\nNao abrir antes de uma eventual rotulagem humana.\n")
    print(f"selado: {nome} | {len(te)} predicoes (nao exibidas)")


def selar(C):
    import joblib
    assert (sm.AQUI / "resultado_cofre.json").exists(), "abra o cofre antes"
    sm.final(C)
    pool, D = C["pool"], C["D"]
    y, g, tx = C["Y"][pool], C["GR"][pool], C["TXT"]
    te = D.uid[D.teste100 & D.texto_pt.notna()].to_numpy()
    extra = f"n_treino: {len(pool)}"
    if ESCOLHIDO != SERAFIM:
        E = sm.emb(C, sm.S335)
        m = sm._busca(sm._lr(), sm.GRADE_C, E[pool], y, g)
        p = PASTA / "motores" / "serafim335_logreg"
        _sela(p, SERAFIM, D, te, sm._proba(m, E[te]), extra)
        joblib.dump(m, p / "classificador.joblib")
        (p / "encoder.txt").write_text(sm.S335)
    if ESCOLHIDO != TFIDF:
        m = sm._busca(make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced")),
                      {"linearsvc__C": [0.1, 1, 10]}, tx[pool], y, g)
        p = PASTA / "motores" / "tfidf_svm"
        _sela(p, TFIDF, D, te, sm._proba(m, tx[te]), extra)
        joblib.dump(m, p / "classificador.joblib")
    P = sm.llm_dinamico(C, pool, te)
    C["ollama"].descarrega()
    p = PASTA / "motores" / "qwen3_8b_dinamico"
    _sela(p, QWEN, D, te, np.asarray(P), extra)
    (p / "exemplos_rids.json").write_text(json.dumps(D.rid.to_numpy()[pool].tolist()))


def exportar(C):
    """So o conjunto do protocolo §2: os 100 do teste neutro e seus quase-duplicatas ficam de fora."""
    import joblib
    D, pool = C["D"], C["pool"]
    assert not D.teste100.to_numpy()[pool].any()
    dobra = {int(u): i for i, (_, te) in enumerate(sm.dobras(C)) for u in te}
    cofre_ = set(C["cofre"].tolist())
    pd.DataFrame({"rid": D.rid.to_numpy()[pool], "origem": D.origem.to_numpy()[pool], "grupo": C["GR"][pool],
                  "divisao": ["cofre" if u in cofre_ else "dev" for u in pool.tolist()],
                  "dobra": [dobra.get(u, -1) for u in pool.tolist()], "classe": C["Y"][pool],
                  "texto_pt": C["TXT"][pool], "texto_en": D.texto_en.to_numpy()[pool]}).to_csv(PASTA / "treino.csv", index=False)
    # amostra do desenvolvimento, para comparar as probabilidades entre Python 3.14 e 3.12
    amostra = np.sort(np.random.default_rng(sm.SEED).choice(C["dev"], 60, replace=False))
    rids = D.rid.to_numpy()[amostra].tolist()
    res = {}
    m = joblib.load(PASTA / "classificador.joblib")
    res[ESCOLHIDO] = sm._proba(m, sm.emb(C, (PASTA / "encoder.txt").read_text())[amostra]).tolist()
    m = joblib.load(PASTA / "motores" / "serafim335_logreg" / "classificador.joblib")
    res[SERAFIM] = sm._proba(m, sm.emb(C, sm.S335)[amostra]).tolist()
    m = joblib.load(PASTA / "motores" / "tfidf_svm" / "classificador.joblib")
    res[TFIDF] = sm._proba(m, C["TXT"][amostra]).tolist()
    (PASTA / "paridade.json").write_text(json.dumps(dict(rids=rids, classes=sm.CL, probabilidades=res), ensure_ascii=False))
    print(f"treino.csv: {len(pool)} itens | amostra de paridade: {len(rids)} itens")


def exportar_oof(C):
    """Predicoes fora de dobra do desenvolvimento em portugues, por rid, para o teste pareado entre idiomas."""
    pasta = sm.AQUI / "oof_pt"
    pasta.mkdir(exist_ok=True)
    rid = C["D"].rid.to_numpy()
    nomes = {ESCOLHIDO: "e5_logreg", TFIDF: "tfidf_svm", QWEN: "qwen3_dinamico"}
    for d in sm.le_oof():
        if d["nome"] in nomes:
            u = np.array([int(k) for k in d["P"]])
            P = np.array(list(d["P"].values()))
            pd.DataFrame(P, columns=sm.CL).assign(rid=rid[u]).to_csv(pasta / f"{nomes[d['nome']]}.csv", index=False)
    print("oof_pt:", sorted(f.name for f in pasta.glob("*.csv")))


if __name__ == "__main__":
    cl.fixa_sementes(sm.SEED)
    dict(limiares=limiares, cofre=cofre, selar=selar, exportar=exportar, exportar_oof=exportar_oof)[sys.argv[1]](sm.carrega())
