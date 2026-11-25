"""Selecao do classificador (protocolo descrito na Secao 4.3 do TCC).

Uso:  python selecao_modelos.py baratos | caros | llm | decisao | elementos | escolher | cofre | final
Cada candidato grava as predicoes fora de dobra em oof/ e nao roda de novo se o arquivo existir.
So imprime agregados: os 100 do teste neutro ficam fora e o aluno ainda pode rotula-los.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.update(TOKENIZERS_PARALLELISM="false", TQDM_DISABLE="1", TORCH_DISABLE_NATIVE_JIT="1",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", USE_TF="0")
warnings.filterwarnings("ignore")
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

import comparacao_lib as cl

OOF = AQUI / "oof"
OOF.mkdir(exist_ok=True)
SEED = cl.SEED
CL = cl.CLASSES
S335 = "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir"
S100 = "PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir"
E5 = "intfloat/multilingual-e5-base"
BERT = "neuralmind/bert-base-portuguese-cased"
ENCODERS = {"Serafim-100m": S100, "Serafim-335m": S335, "multilingual-e5-base": E5,
            "paraphrase-multilingual-mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            "BERTimbau base": BERT, "BERTimbau-STS": "rufimelo/bert-base-portuguese-cased-sts",
            "infoxlm-large": "microsoft/infoxlm-large"}


# ------------------------------------------------------------------------ dados
def carrega():
    """Conjunto da secao 2 do protocolo, ja dividido em desenvolvimento e cofre."""
    D, _ = cl.carregar_dados()
    D["grupo"] = cl.grupos_quase_duplicatas(D.texto_en.tolist())
    GR = D.grupo.to_numpy()
    proib = set(GR[D.teste100.to_numpy()].tolist())
    gar = D.uid[(D.origem == "garcia") & ~D.grupo.isin(proib)].to_numpy()
    pr = cl.treinavel_prata(D)
    pr = pr[[g not in proib for g in GR[pr]]]
    pool = np.concatenate([gar, pr])
    Y = np.where(D.origem == "garcia", D.ouro_classe, D.prata_classe).astype(object)
    YE = np.where(D.origem == "garcia", D.ouro_elemento, D.prata_elemento).astype(object)
    macro = D.fonte.map(lambda f: "garcia" if f == "garcia" else ("llis" if f == "llis" else "outras")).to_numpy(object)
    estr = np.array([f"{a}|{b}" for a, b in zip(macro[pool], Y[pool])])
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(pool, estr, GR[pool]))
    return dict(D=D, GR=GR, pool=pool, dev=pool[tr], cofre=pool[te], Y=Y, YE=YE, macro=macro,
                TXT=D.texto_pt.fillna("").to_numpy(object), gar=gar, pr=pr)


def dobras(C, rep=0):
    dev, GR, Y, macro = C["dev"], C["GR"], C["Y"], C["macro"]
    estr = np.array([f"{a}|{b}" for a, b in zip(macro[dev], Y[dev])])
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + rep).split(dev, estr, GR[dev]):
        assert not set(GR[dev[a]]) & set(GR[dev[b]])
        yield dev[a], dev[b]


def emb(C, nome, max_len=256):
    tx = C["TXT"]
    if nome == E5:
        tx = np.array(["query: " + str(t) for t in tx], dtype=object)
    return cl.embeddings(nome, tx.tolist(), max_len=max_len)


def emb_janelas(C, nome=S335, tam=200, passo=150):
    """Media das janelas de `tam` palavras: nao descarta o fim dos textos longos."""
    pedacos, dono = [], []
    for i, t in enumerate(C["TXT"]):
        pal = str(t).split()
        for ini in range(0, max(len(pal) - tam + passo, 1), passo):
            pedacos.append(" ".join(pal[ini:ini + tam])); dono.append(i)
    dono = np.array(dono)
    E = cl.embeddings(nome, pedacos, max_len=256)
    out = np.vstack([E[dono == i].mean(0) for i in range(len(C["TXT"]))])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


# ---------------------------------------------------------------------- modelos
GRADE_C = {"C": [0.1, 1, 10, 100]}


def _busca(est, grade, X, y, g, w=None):
    kw = {} if w is None else {"sample_weight": w}
    return GridSearchCV(est, grade, cv=GroupKFold(3), scoring="f1_macro", n_jobs=4).fit(X, y, groups=g, **kw).best_estimator_


def _lr():
    return LogisticRegression(class_weight="balanced", max_iter=3000)


def _proba(m, X):
    if hasattr(m, "predict_proba"):
        P = m.predict_proba(X)
    else:
        d = m.decision_function(X)
        P = np.exp(d - d.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
    cols = list(m.classes_)
    return np.column_stack([P[:, cols.index(c)] if c in cols else np.zeros(len(P)) for c in CL])


def enc_lr(E):
    def fp(C, tr, te):
        m = _busca(_lr(), GRADE_C, E[tr], C["Y"][tr], C["GR"][tr])
        return _proba(m, E[te])
    return fp


def enc_cabeca(E, est, grade):
    def fp(C, tr, te):
        return _proba(_busca(est, grade, E[tr], C["Y"][tr], C["GR"][tr]), E[te])
    return fp


def tfidf(clf, grade, char=False):
    def fp(C, tr, te):
        if char:
            v = FeatureUnion([("p", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                              ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True))])
        else:
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        est = make_pipeline(v, clf())
        nome = est.steps[-1][0]
        g = {f"{nome}__{k}": x for k, x in grade.items()}
        return _proba(_busca(est, g, C["TXT"][tr], C["Y"][tr], C["GR"][tr]), C["TXT"][te])
    return fp


def votos_suaves(C):
    """Proporcao dos votos dos 3 chats por item da prata (Garcia: rotulo humano, um so)."""
    D = C["D"]
    V = cl.votos_modelos(D.rid[C["pr"]].tolist())
    mapa = D.set_index("rid").uid
    P = np.zeros((len(D), 3))
    for rid, lin in V.iterrows():
        vs = [lin[f"{m}_classe"] for m in ("claude", "chatgpt", "gemini")]
        vs = [v for v in vs if isinstance(v, str)]
        for v in vs:
            P[mapa[rid], CL.index(v)] += 1 / len(vs)
    for u in C["gar"]:
        P[u, CL.index(C["Y"][u])] = 1
    return P


def suave(E):
    def fp(C, tr, te):
        P = C.setdefault("suave", votos_suaves(C))
        # cada item vira ate 3 linhas, com peso = proporcao de votos naquela classe
        it, cl_, w = np.nonzero(P[tr])[0], np.nonzero(P[tr])[1], P[tr][np.nonzero(P[tr])]
        X, y = E[tr][it], np.array(CL, dtype=object)[cl_]
        m = _busca(_lr(), GRADE_C, X, y, C["GR"][tr][it], w)
        return _proba(m, E[te])
    return fp


def com_peso(E, regra):
    def fp(C, tr, te):
        w = regra(C, tr)
        return _proba(_busca(_lr(), GRADE_C, E[tr], C["Y"][tr], C["GR"][tr], w), E[te])
    return fp


def peso_acordo(C, tr):
    return np.where(C["D"].prata_acordo.to_numpy(object)[tr] == "2/3", 2 / 3, 1.0)


def peso_garcia(C, tr):
    return np.where(C["D"].origem.to_numpy(object)[tr] == "garcia", 2.0, 1.0)


def poda_confiante(E):
    """Aprendizado confiante (Northcutt et al., 2021), so na prata: tira o item cuja classe confiante
    difere do voto. Implementacao propria da contagem pela media de p(c) dos itens rotulados c."""
    def fp(C, tr, te):
        y, g = C["Y"][tr], C["GR"][tr]
        Pi = np.zeros((len(tr), 3))
        for a, b in GroupKFold(5).split(tr, y, g):
            Pi[b] = _proba(_lr().set_params(C=10).fit(E[tr][a], y[a]), E[tr][b])
        t = np.array([Pi[y == c, i].mean() for i, c in enumerate(CL)])
        acima = Pi >= t
        conf = np.where(acima.any(1), (Pi * acima).argmax(1), -1)
        ruim = (conf >= 0) & (conf != np.array([CL.index(v) for v in y]))
        prata = C["D"].origem.to_numpy(object)[tr] == "prata"
        fica = ~(ruim & prata)
        C.setdefault("podados", []).append(int((~fica).sum()))
        return _proba(_busca(_lr(), GRADE_C, E[tr][fica], y[fica], g[fica]), E[te])
    return fp


def _bases(C):
    return [tfidf(_lr, {"C": [1, 10, 100]}, char=True), enc_lr(emb(C, S335)), enc_lr(emb(C, E5))]


def media_prob(C, tr, te):
    return np.mean([f(C, tr, te) for f in _bases(C)], axis=0)


def empilha(C, tr, te):
    y, g = C["Y"][tr], C["GR"][tr]
    bases = _bases(C)
    Z = np.zeros((len(tr), 3 * len(bases)))
    for a, b in GroupKFold(4).split(tr, y, g):
        for j, f in enumerate(bases):
            Z[b, 3 * j:3 * j + 3] = f(C, tr[a], tr[b])
    meta = _busca(_lr(), {"C": [0.1, 1, 10]}, Z, y, g)
    Zt = np.hstack([f(C, tr, te) for f in bases])
    return _proba(meta, Zt)


def trivial(C, tr, te):
    return _proba(DummyClassifier(strategy="most_frequent").fit(C["TXT"][tr], C["Y"][tr]), C["TXT"][te])


def ancoras(C, tr, te):
    anc = pd.read_csv(cl.DADOS / "sei_tbq_ancoras_pt.csv")
    A = cl.embeddings(S335, anc.ancora_pt.astype(str).tolist(), max_len=256)
    Cen = np.vstack([A[anc.classe.values == c].mean(0) for c in CL])
    Cen /= np.linalg.norm(Cen, axis=1, keepdims=True)
    S = emb(C, S335)[te] @ Cen.T
    S = np.exp(10 * S)
    return S / S.sum(1, keepdims=True)


def barato(C):
    lr_txt = lambda: LogisticRegression(class_weight="balanced", max_iter=3000)
    E = emb(C, S335)
    cand = [("Trivial (classe majoritária)", "1. Piso", 0, trivial),
            ("Zero-shot (âncoras do TBQ)", "1. Piso", 0, ancoras),
            ("TF-IDF palavras + SVM linear", "2. Lexical", 1, tfidf(lambda: LinearSVC(class_weight="balanced"), {"C": [0.1, 1, 10]})),
            ("TF-IDF palavras+caracteres + LogReg", "2. Lexical", 1, tfidf(lr_txt, {"C": [1, 10, 100]}, char=True)),
            ("TF-IDF + Complement NB", "2. Lexical", 1, tfidf(ComplementNB, {"alpha": [0.1, 0.5, 1]}))]
    for n, m in ENCODERS.items():
        cand.append((f"{n} + LogReg", "3. Congelado", 2, enc_lr(emb(C, m))))
    cand += [("Serafim-335m + SVM linear", "3b. Outras cabeças", 3, enc_cabeca(E, LinearSVC(class_weight="balanced"), {"C": [0.1, 1, 10]})),
             ("Serafim-335m + kNN", "3b. Outras cabeças", 3, enc_cabeca(E, KNeighborsClassifier(metric="cosine", weights="distance"), {"n_neighbors": [3, 7, 15]})),
             ("Serafim-335m + Random Forest", "3b. Outras cabeças", 3, enc_cabeca(E, RandomForestClassifier(300, class_weight="balanced", random_state=SEED), {"max_depth": [None, 12]})),
             ("Serafim-335m janelas + LogReg", "3b. Outras cabeças", 3, enc_lr(emb_janelas(C))),
             ("Serafim-335m + LogReg, rótulo suave", "4. Rótulo ruidoso", 3, suave(E)),
             ("Serafim-335m + LogReg, peso por acordo", "4. Rótulo ruidoso", 3, com_peso(E, peso_acordo)),
             ("Serafim-335m + LogReg, Garcia peso 2", "4. Rótulo ruidoso", 3, com_peso(E, peso_garcia)),
             ("Serafim-335m + LogReg, poda confiante", "4. Rótulo ruidoso", 3, poda_confiante(E)),
             ("Média de probabilidades (TF-IDF, Serafim, e5)", "5. Combinação", 3, media_prob),
             ("Empilhamento (TF-IDF, Serafim, e5)", "5. Combinação", 3, empilha)]
    return cand


def setfit_fp(C, tr, te):
    from datasets import Dataset
    from setfit import SetFitModel, Trainer as T, TrainingArguments as A
    m = SetFitModel.from_pretrained(S100)
    m.model_body.max_seq_length = 128
    ds = Dataset.from_dict({"text": list(C["TXT"][tr]), "label": [CL.index(v) for v in C["Y"][tr]]})
    T(model=m, train_dataset=ds, args=A(batch_size=16, num_epochs=1, num_iterations=5, seed=SEED, report_to="none",
                                        show_progress_bar=False)).train()
    P = np.asarray(m.predict_proba(list(C["TXT"][te]), as_numpy=True))
    del m; cl.libera()
    return P


def ajuste_fino(mid):
    def fp(C, tr, te):
        import torch
        from transformers import AutoModelForSequenceClassification as M, AutoTokenizer, Trainer, TrainingArguments
        tk = AutoTokenizer.from_pretrained(mid)
        enc = tk(list(C["TXT"][tr]), truncation=True, padding="max_length", max_length=256)
        lab = [CL.index(v) for v in C["Y"][tr]]

        class DS(torch.utils.data.Dataset):
            def __len__(s): return len(lab)
            def __getitem__(s, i):
                d = {k: torch.tensor(v[i]) for k, v in enc.items()}
                d["labels"] = torch.tensor(lab[i])
                return d
        mdl = M.from_pretrained(mid, num_labels=3)
        a = TrainingArguments(output_dir=str(cl.CACHE / "ajuste"), num_train_epochs=4, per_device_train_batch_size=8,
                              learning_rate=3e-5, weight_decay=0.01, warmup_steps=10, logging_strategy="no",
                              save_strategy="no", seed=SEED, report_to="none", fp16=torch.cuda.is_available(),
                              disable_tqdm=True)
        Trainer(model=mdl, args=a, train_dataset=DS()).train()
        mdl.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(te), 16):
                b = tk(list(C["TXT"][te][i:i + 16]), truncation=True, padding=True, max_length=256, return_tensors="pt").to(mdl.device)
                out.append(torch.softmax(mdl(**b).logits, -1).cpu().numpy())
        del mdl; cl.libera()
        return np.vstack(out)
    return fp


def caro():
    return [("SetFit (Serafim-100m)", "6. Ajuste fino", 4, setfit_fp),
            ("BERTimbau ajustado", "6. Ajuste fino", 4, ajuste_fino(BERT)),
            ("Serafim-100m ajustado", "6. Ajuste fino", 4, ajuste_fino(S100))]


# ------------------------------------------------------------------------- LLM
def llm_estatico(C, tr, te):
    import comparacao_llm as ll
    D = C["D"].copy(); D["y"] = C["Y"]
    ex = ll.escolhe_exemplos(D, tr, "y", CL, 4)
    sis = ll.monta_sistema("classe", [(D.at[i, "texto_pt"], ll.LETRAS_CLASSE[CL.index(l)]) for i, l in ex])
    assert not set(C["GR"][[i for i, _ in ex]]) & set(C["GR"][te])
    r = ll.prediz(C.setdefault("ollama", ll.Ollama("qwen3:8b")), sis, C["TXT"][te].tolist(), ll.LETRAS_CLASSE, CL)
    P = r["P"]
    return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)


def llm_dinamico(C, tr, te):
    """Few-shot por item: os 8 vizinhos mais proximos no treino da dobra, por Serafim-335m."""
    import comparacao_llm as ll
    E = emb(C, S335)
    ol = C.setdefault("ollama", ll.Ollama("qwen3:8b"))
    out = []
    for k, u in enumerate(te, 1):
        viz = tr[np.argsort(-(E[tr] @ E[u]))[:8]][::-1]
        ex = [(C["TXT"][i], ll.LETRAS_CLASSE[CL.index(C["Y"][i])]) for i in viz]
        p = np.array(ol.pergunta(ll.monta_sistema("classe", ex), ll.corta(C["TXT"][u]), ll.LETRAS_CLASSE)["p"])
        out.append(p / max(p.sum(), 1e-12))
        if k % 25 == 0:
            print(f"     {k}/{len(te)}", flush=True)
    return np.array(out)


def registra(C, nome, grupo, custo, fp, reps=1):
    arq = OOF / f"{hashlib.sha1(nome.encode()).hexdigest()[:12]}.json"
    if arq.exists():
        return
    t0, pred, f1s = time.time(), {}, []
    for r in range(reps):
        for tr, te in dobras(C, r):
            P = fp(C, tr, te)
            p = np.array(CL, dtype=object)[np.asarray(P).argmax(1)]
            f1s.append(cl.f1_macro(C["Y"][te], p, CL))
            if r == 0:
                pred.update({int(u): [float(x) for x in l] for u, l in zip(te, P)})
    arq.write_text(json.dumps(dict(nome=nome, grupo=grupo, custo=custo, f1_dobras=f1s, segundos=time.time() - t0, P=pred)))
    u = np.array(list(pred)); pp = np.array(CL, dtype=object)[np.array(list(pred.values())).argmax(1)]
    print(f"{nome:<48} F1 {cl.f1_macro(C['Y'][u], pp, CL):.3f}  dobras {np.mean(f1s):.3f}±{np.std(f1s):.3f}  {time.time() - t0:.0f}s", flush=True)
    cl.libera()


def estagio_decisao(C):
    import comparacao_decisao as dc
    desc = dc.DESC_CLASSE if hasattr(dc, "DESC_CLASSE") else None
    assert desc, "descricoes das classes nao encontradas em comparacao_decisao"
    instr = dc.INSTR_CLASSE if hasattr(dc, "INSTR_CLASSE") else "Qual a origem deste risco de projeto de software?"
    dev = C["dev"]
    tx = C["TXT"][dev].tolist()

    def fixo(P):
        idx = {int(u): i for i, u in enumerate(dev)}
        return lambda C_, tr, te: P[[idx[int(u)] for u in te]]
    arq = OOF / f"{hashlib.sha1('laya-multilingual'.encode()).hexdigest()[:12]}.json"
    if not arq.exists():
        P, _ = dc.laya_prediz(tx, CL, desc, instr)
        registra(C, "laya-multilingual", "7. LLM e decisão", 5, fixo(P))
    arq = OOF / f"{hashlib.sha1('JEV-9B (4 bits)'.encode()).hexdigest()[:12]}.json"
    if not arq.exists():
        j = dc.Jev()
        P, _ = dc.jev_prediz(j, tx, CL, desc, instr, "selecao")
        registra(C, "JEV-9B (4 bits)", "7. LLM e decisão", 5, fixo(P))


# ------------------------------------------------------------------ resultados
def resumo(y, p, rot=CL):
    lo, hi = cl.ic_bootstrap(y, p, "f1", rotulos=rot)
    return dict(n=len(y), f1=cl.f1_macro(y, p, rot), f1_lo=lo, f1_hi=hi, acc=cl.acuracia(y, p),
                kappa=cohen_kappa_score(list(y), list(p)))


def le_oof():
    out = []
    for f in OOF.glob("*.json"):
        d = json.loads(f.read_text())
        out.append(d)
    return out


def dif_ic(y, pa, pb, n=2000, seed=SEED):
    """IC95% bootstrap pareado de F1(a) - F1(b), sobre itens."""
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(cl.f1_macro(y[i], pa[i], CL) - cl.f1_macro(y[i], pb[i], CL))
    return np.percentile(v, [2.5, 97.5])


def escolher(C):
    M = le_oof()
    Y, orig = C["Y"], C["D"].origem.to_numpy(object)
    dev = np.sort(C["dev"])
    pr = {}
    linhas = []
    for d in M:
        u = np.array([int(k) for k in d["P"]])
        P = np.array(list(d["P"].values()))
        ord_ = np.argsort(u)
        if not np.array_equal(u[ord_], dev):
            print("  INCOMPLETO:", d["nome"]); continue
        p = np.array(CL, dtype=object)[P[ord_].argmax(1)]
        pr[d["nome"]] = p
        ga = orig[dev] == "garcia"
        a, b, c = resumo(Y[dev], p), resumo(Y[dev][ga], p[ga]), resumo(Y[dev][~ga], p[~ga])
        linhas.append(dict(modelo=d["nome"], grupo=d["grupo"], custo=d["custo"], F1=a["f1"], F1_lo=a["f1_lo"], F1_hi=a["f1_hi"],
                           acc=a["acc"], kappa=a["kappa"], F1_garcia=b["f1"], gar_lo=b["f1_lo"], gar_hi=b["f1_hi"],
                           F1_prata=c["f1"], prata_lo=c["f1_lo"], prata_hi=c["f1_hi"],
                           F1_dobras=np.mean(d["f1_dobras"]), dp_dobras=np.std(d["f1_dobras"]), n_dobras=len(d["f1_dobras"]), segundos=d["segundos"]))
    T = pd.DataFrame(linhas).sort_values("F1", ascending=False).reset_index(drop=True)
    y = Y[dev].astype(object); ga = orig[dev] == "garcia"
    lid = T.modelo[0]
    empate = []
    for m in T.modelo:
        lo, hi = (0, 0) if m == lid else dif_ic(y, pr[lid], pr[m])
        if m == lid or lo <= 0:
            empate.append(m)
        T.loc[T.modelo == m, ["dif_lo", "dif_hi"]] = [lo, hi]
    T["empata_lider"] = T.modelo.isin(empate)
    sub = T[T.empata_lider]
    mg = sub.sort_values("F1_garcia", ascending=False).modelo.iloc[0]
    fica = []
    for m in sub.modelo:
        lo, hi = (0, 0) if m == mg else dif_ic(y[ga], pr[mg][ga], pr[m][ga])
        T.loc[T.modelo == m, ["gar_dif_lo", "gar_dif_hi"]] = [lo, hi]
        if m == mg or lo <= 0:
            fica.append(m)
    T["passa_trava"] = T.modelo.isin(fica)
    esc = T[T.passa_trava].sort_values(["custo", "F1_garcia"], ascending=[True, False]).modelo.iloc[0]
    T["escolhido"] = T.modelo == esc
    T.to_csv(AQUI / "ranking_desenvolvimento.csv", index=False)
    print(T[["modelo", "custo", "F1", "F1_lo", "F1_hi", "F1_garcia", "F1_prata", "empata_lider", "passa_trava", "escolhido"]].round(3).to_string())
    (AQUI / "ESCOLHA.json").write_text(json.dumps(dict(modelo=esc, lider=lid, melhor_garcia=mg), ensure_ascii=False, indent=1))
    print("ESCOLHIDO:", esc)


def por_nome(C, nome):
    for n, g, c, f in barato(C) + caro():
        if n == nome:
            return f
    raise KeyError(nome)


def cofre(C):
    arq = AQUI / "resultado_cofre.json"
    if arq.exists():
        print("COFRE JA ABERTO:", arq); return
    esc = json.loads((AQUI / "ESCOLHA.json").read_text())["modelo"]
    nomes = list(dict.fromkeys([esc, "Serafim-335m + LogReg", "TF-IDF palavras + SVM linear"]))
    tr, te = C["dev"], C["cofre"]
    assert not set(C["GR"][tr]) & set(C["GR"][te])
    Y, D = C["Y"], C["D"]
    res, pred = {}, {}
    y = Y[te].astype(object)
    orig, macro, ac = D.origem.to_numpy(object)[te], C["macro"][te], D.prata_acordo.to_numpy(object)[te]
    for n in nomes:
        P = por_nome(C, n)(C, tr, te)
        p = np.array(CL, dtype=object)[P.argmax(1)]
        pred[n] = (P, p)
        r = dict(conjunto=resumo(y, p))
        for rot, m in [("garcia_humano", orig == "garcia"), ("prata_voto", orig == "prata"), ("llis", macro == "llis"),
                       ("outras", macro == "outras"), ("acordo_3_3", ac == "3/3"), ("acordo_2_3", ac == "2/3")]:
            r[rot] = resumo(y[m], p[m])
        conf = P.max(1); ok = p == y
        bins = np.minimum((conf * 10).astype(int), 9)
        r["ece"] = float(sum((bins == b).mean() * abs(ok[bins == b].mean() - conf[bins == b].mean()) for b in range(10) if (bins == b).any()))
        r["cobertura"] = [dict(limiar=t, cobertura=float((conf >= t).mean()), acerto=float(ok[conf >= t].mean()) if (conf >= t).any() else None)
                          for t in (0, .4, .5, .6, .7, .8, .9)]
        res[n] = r
    res["mcnemar"] = {n: cl.mcnemar_exato(y, pred[esc][1], pred[n][1]) for n in nomes if n != esc}
    res["escolhido"] = esc
    arq.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float)[:6000])


def elementos(C):
    """Tarefa secundaria: flat x hierarquico por classe-pai (LCPN), Serafim-335m e TF-IDF, 5 dobras."""
    Y, YE, TXT = C["Y"], C["YE"], C["TXT"]
    linhas = []
    E = emb(C, S335)

    def base(rep):
        return (lambda: LogisticRegression(class_weight="balanced", max_iter=3000, C=10)) if rep == "enc" else \
            (lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced")))
    for rep, X in [("Serafim-335m + LogReg", E), ("TF-IDF + SVM", TXT)]:
        mk = base("enc" if rep.startswith("Sera") else "txt")
        for tipo in ("plano", "hierárquico"):
            u, ps = [], []
            for tr, te in dobras(C):
                if tipo == "plano":
                    p = mk().fit(X[tr], YE[tr]).predict(X[te])
                else:
                    pc = mk().fit(X[tr], Y[tr]).predict(X[te])
                    p = np.empty(len(te), dtype=object)
                    for c in CL:
                        a, b = tr[Y[tr] == c], pc == c
                        if b.any():
                            p[b] = mk().fit(X[a], YE[a]).predict(X[te[b]])
                u += te.tolist(); ps += list(p)
            u = np.array(u)
            r = resumo(YE[u].astype(object), np.array(ps, dtype=object), cl.ELEMENTOS)
            ga = C["D"].origem.to_numpy(object)[u] == "garcia"
            r2 = resumo(YE[u][ga].astype(object), np.array(ps, dtype=object)[ga], cl.ELEMENTOS)
            linhas.append(dict(modelo=rep, tipo=tipo, **r, f1_garcia=r2["f1"]))
    T = pd.DataFrame(linhas); T.to_csv(AQUI / "elementos.csv", index=False)
    print(T.round(3).to_string())


def final(C):
    """Modelo final: so implementado para o que for escolhido; ver ESCOLHA.json."""
    import joblib
    esc = json.loads((AQUI / "ESCOLHA.json").read_text())["modelo"]
    assert (AQUI / "resultado_cofre.json").exists(), "abra o cofre antes"
    pasta = AQUI / "modelo_final"; pasta.mkdir(exist_ok=True)
    pool = C["pool"]
    y, g, tx = C["Y"][pool], C["GR"][pool], C["TXT"]
    D = C["D"]
    te = D.uid[D.teste100 & D.texto_pt.notna()].to_numpy()
    selado = pasta / "predicoes_teste_neutro_SELADO.csv"
    if esc.startswith("TF-IDF palavras + SVM"):
        m = _busca(make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced")),
                   {"linearsvc__C": [0.1, 1, 10]}, tx[pool], y, g)
        P = _proba(m, tx[te])
    elif esc.startswith("TF-IDF palavras+caracteres"):
        v = FeatureUnion([("p", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                          ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True))])
        m = _busca(make_pipeline(v, _lr()), {"logisticregression__C": [1, 10, 100]}, tx[pool], y, g)
        P = _proba(m, tx[te])
    elif esc.endswith("+ LogReg") and esc[:-len(" + LogReg")] in ENCODERS:
        mid = ENCODERS[esc[:-len(" + LogReg")]]
        E = emb(C, mid)
        m = _busca(_lr(), GRADE_C, E[pool], y, g)
        P = _proba(m, E[te])
        (pasta / "encoder.txt").write_text(mid)
    else:
        raise SystemExit(f"Modelo final de '{esc}' ainda nao implementado")
    joblib.dump(m, pasta / "classificador.joblib")
    pd.DataFrame({"rid": D.rid.to_numpy()[te], "classe": np.array(CL, dtype=object)[P.argmax(1)], "confianca": P.max(1)}).to_csv(selado, index=False)
    h = hashlib.sha256(selado.read_bytes()).hexdigest()
    (pasta / "SELO.txt").write_text(f"{h}  {selado.name}\nmodelo: {esc}\nn_treino: {len(pool)}\nNao abrir antes de uma eventual rotulagem humana.\n")
    print(f"modelo final salvo: {esc} | n_treino {len(pool)} | {len(te)} predicoes seladas (nao exibidas)")


if __name__ == "__main__":
    cl.fixa_sementes(SEED)
    C = carrega()
    est = sys.argv[1]
    print(f"conjunto {len(C['pool'])} | dev {len(C['dev'])} | cofre {len(C['cofre'])} | "
          f"Garcia no cofre {int((C['D'].origem.to_numpy(object)[C['cofre']] == 'garcia').sum())}", flush=True)
    if est == "baratos":
        for n, g, c, f in barato(C):
            registra(C, n, g, c, f, reps=4 if c < 3 else 1 if n.startswith(("Média", "Empilh")) else 4)
    elif est == "caros":
        for n, g, c, f in caro():
            try:
                registra(C, n, g, c, f)
            except Exception as e:
                print(f"{n} FALHOU: {type(e).__name__}: {str(e)[:300]}", flush=True); cl.libera()
    elif est == "llm":
        registra(C, "Qwen3-8B few-shot estático", "7. LLM e decisão", 5, llm_estatico)
        registra(C, "Qwen3-8B few-shot dinâmico (kNN)", "7. LLM e decisão", 5, llm_dinamico)
    elif est == "decisao":
        estagio_decisao(C)
    else:
        dict(elementos=elementos, escolher=escolher, cofre=cofre, final=final)[est](C)
