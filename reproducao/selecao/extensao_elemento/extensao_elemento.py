"""Elemento (13 classes) para os 39 candidatos da seleção.

Mesmo protocolo da seleção: mesmo conjunto (Garcia + 505 da prata), mesmas dobras do
desenvolvimento (588 itens), mesmos candidatos. Muda só o alvo: o elemento da taxonomia do SEI
no lugar da classe. É medida descritiva: o protocolo não tinha regra de escolha para o elemento,
e nada aqui muda o motor do sistema.

Adaptações ao alvo de 13 rótulos (o código da seleção supunha 3 em seis pontos):
- rótulo suave: votos de elemento dos três chats;
- poda confiante, empilhamento, ajuste fino: largura 13;
- SetFit: colunas mapeadas pelos rótulos vistos no treino da dobra;
- piso pelas âncoras: centróide das âncoras de cada elemento;
- SLMs com prompt: tarefa "elemento", letras A a M; versão estática com 1 exemplo por elemento
  (13 exemplos, perto dos 12 da classe); versão dinâmica com os mesmos 8 vizinhos;
- JEV-9B e laya: descrições e instrução de elemento.

Nada é gravado fora desta pasta. Uso: python extensao_elemento.py baratos|caros|decisao|llm|ranking
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI.parent), str(AQUI.parent.parent)]
import comparacao_lib as cl  # noqa: E402
import selecao_modelos as sm  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

CL = cl.ELEMENTOS
K = len(CL)
sm.CL = CL
sm.OOF = AQUI / "oof"
sm.OOF.mkdir(exist_ok=True)
sm.AQUI = AQUI

SLMS = [("Qwen3-8B", "qwen3:8b"), ("gemma2-9B", "gemma2:9b"), ("mistral-7B", "mistral:7b"),
        ("aya-expanse-8B", "aya-expanse:8b"), ("llama3.1-8B", "llama3.1:8b"), ("phi4-mini-3.8B", "phi4-mini:3.8b")]


# ------------------------------------------------------------ versões de 13 rótulos
def votos_suaves(C):
    D = C["D"]
    V = cl.votos_modelos(D.rid[C["pr"]].tolist())
    mapa = D.set_index("rid").uid
    P = np.zeros((len(D), K))
    for rid, lin in V.iterrows():
        vs = [lin[f"{m}_elemento"] for m in ("claude", "chatgpt", "gemini")]
        vs = [v for v in vs if isinstance(v, str) and v in CL]
        for v in vs:
            P[mapa[rid], CL.index(v)] += 1 / len(vs)
        if not vs:
            P[mapa[rid], CL.index(C["Y"][mapa[rid]])] = 1
    for u in C["gar"]:
        P[u, CL.index(C["Y"][u])] = 1
    return P


def poda_confiante(E):
    def fp(C, tr, te):
        y, g = C["Y"][tr], C["GR"][tr]
        Pi = np.zeros((len(tr), K))
        for a, b in GroupKFold(5).split(tr, y, g):
            Pi[b] = sm._proba(sm._lr().set_params(C=10).fit(E[tr][a], y[a]), E[tr][b])
        t = np.array([Pi[y == c, i].mean() if (y == c).any() else 1.0 for i, c in enumerate(CL)])
        acima = Pi >= t
        conf = np.where(acima.any(1), (Pi * acima).argmax(1), -1)
        ruim = (conf >= 0) & (conf != np.array([CL.index(v) for v in y]))
        prata = C["D"].origem.to_numpy(object)[tr] == "prata"
        fica = ~(ruim & prata)
        return sm._proba(sm._busca(sm._lr(), sm.GRADE_C, E[tr][fica], y[fica], g[fica]), E[te])
    return fp


def empilha(C, tr, te):
    y, g = C["Y"][tr], C["GR"][tr]
    bases = sm._bases(C)
    Z = np.zeros((len(tr), K * len(bases)))
    for a, b in GroupKFold(4).split(tr, y, g):
        for j, f in enumerate(bases):
            Z[b, K * j:K * j + K] = f(C, tr[a], tr[b])
    meta = sm._busca(sm._lr(), {"C": [0.1, 1, 10]}, Z, y, g)
    return sm._proba(meta, np.hstack([f(C, tr, te) for f in bases]))


def ancoras(C, tr, te):
    anc = pd.read_csv(cl.DADOS / "sei_tbq_ancoras_pt.csv")
    A = cl.embeddings(sm.S335, anc.ancora_pt.astype(str).tolist(), max_len=256)
    assert set(anc.elemento) >= set(CL), set(CL) - set(anc.elemento)
    Cen = np.vstack([A[anc.elemento.values == c].mean(0) for c in CL])
    Cen /= np.linalg.norm(Cen, axis=1, keepdims=True)
    S = np.exp(10 * (sm.emb(C, sm.S335)[te] @ Cen.T))
    return S / S.sum(1, keepdims=True)


def setfit_fp(C, tr, te):
    from datasets import Dataset
    from setfit import SetFitModel, Trainer as T, TrainingArguments as A
    m = SetFitModel.from_pretrained(sm.S100)
    m.model_body.max_seq_length = 128
    ds = Dataset.from_dict({"text": list(C["TXT"][tr]), "label": [CL.index(v) for v in C["Y"][tr]]})
    T(model=m, train_dataset=ds, args=A(batch_size=16, num_epochs=1, num_iterations=5, seed=sm.SEED, report_to="none",
                                        show_progress_bar=False)).train()
    P0 = np.asarray(m.predict_proba(list(C["TXT"][te]), as_numpy=True))
    vistos = list(m.model_head.classes_)
    P = np.zeros((len(te), K))
    for j, c in enumerate(vistos):
        P[:, int(c)] = P0[:, j]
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
        mdl = M.from_pretrained(mid, num_labels=K)
        a = TrainingArguments(output_dir=str(cl.CACHE / "ajuste_elemento"), num_train_epochs=4, per_device_train_batch_size=8,
                              learning_rate=3e-5, weight_decay=0.01, warmup_steps=10, logging_strategy="no",
                              save_strategy="no", seed=sm.SEED, report_to="none", fp16=torch.cuda.is_available(),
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


for nome, f in [("votos_suaves", votos_suaves), ("poda_confiante", poda_confiante), ("empilha", empilha),
                ("ancoras", ancoras), ("setfit_fp", setfit_fp), ("ajuste_fino", ajuste_fino)]:
    setattr(sm, nome, f)


# ------------------------------------------------------------------ SLMs
def estatico(tag):
    def fp(C, tr, te):
        import comparacao_llm as ll
        D = C["D"].copy(); D["y"] = C["Y"]
        ex = ll.escolhe_exemplos(D, tr, "y", CL, 1)
        sis = ll.monta_sistema("elemento", [(D.at[i, "texto_pt"], ll.LETRAS_ELEM[CL.index(l)]) for i, l in ex])
        assert not set(C["GR"][[i for i, _ in ex]]) & set(C["GR"][te])
        r = ll.prediz(C.setdefault(("ollama", tag), ll.Ollama(tag)), sis, C["TXT"][te].tolist(), ll.LETRAS_ELEM, CL)
        P = r["P"]
        return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    return fp


def dinamico(tag):
    def fp(C, tr, te):
        import comparacao_llm as ll
        E = sm.emb(C, sm.S335)
        ol = C.setdefault(("ollama", tag), ll.Ollama(tag))
        out = []
        for k, u in enumerate(te, 1):
            viz = tr[np.argsort(-(E[tr] @ E[u]))[:8]][::-1]
            ex = [(C["TXT"][i], ll.LETRAS_ELEM[CL.index(C["Y"][i])]) for i in viz]
            p = np.array(ol.pergunta(ll.monta_sistema("elemento", ex), ll.corta(C["TXT"][u]), ll.LETRAS_ELEM)["p"])
            out.append(p / max(p.sum(), 1e-12))
            if k % 50 == 0:
                print(f"     {k}/{len(te)}", flush=True)
        return np.array(out)
    return fp


def decisao(C):
    import comparacao_decisao as dc
    dev = C["dev"]
    tx = C["TXT"][dev].tolist()
    idx = {int(u): i for i, u in enumerate(dev)}
    fixo = lambda P: (lambda C_, tr, te: P[[idx[int(u)] for u in te]])
    P, _ = dc.laya_prediz(tx, CL, dc.DESC_ELEM, dc.INSTR_ELEM)
    sm.registra(C, "laya-multilingual", "7. LLM e decisão", 5, fixo(P))
    j = dc.Jev()
    P, _ = dc.jev_prediz(j, tx, CL, dc.DESC_ELEM, dc.INSTR_ELEM, "selecao_elemento")
    sm.registra(C, "JEV-9B (4 bits)", "7. LLM e decisão", 5, fixo(P))


def ranking(C):
    Y, orig = C["Y"], C["D"].origem.to_numpy(object)
    dev = np.sort(C["dev"])
    linhas = []
    for f in sm.OOF.glob("*.json"):
        d = json.loads(f.read_text())
        u = np.array([int(k) for k in d["P"]]); o = np.argsort(u)
        if not np.array_equal(u[o], dev):
            print("  INCOMPLETO:", d["nome"]); continue
        p = np.array(CL, dtype=object)[np.array(list(d["P"].values()))[o].argmax(1)]
        ga = orig[dev] == "garcia"
        linhas.append(dict(modelo=d["nome"], grupo=d["grupo"], custo=d["custo"],
                           F1=cl.f1_macro(Y[dev], p, CL), F1_garcia=cl.f1_macro(Y[dev][ga], p[ga], CL),
                           F1_prata=cl.f1_macro(Y[dev][~ga], p[~ga], CL), acc=float((Y[dev] == p).mean()),
                           segundos=d["segundos"]))
    T = pd.DataFrame(linhas).sort_values("F1", ascending=False)
    T.to_csv(AQUI / "ranking_elemento.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    cl.fixa_sementes(sm.SEED)
    C = sm.carrega()
    C["Y"] = C["YE"].astype(object)
    est = sys.argv[1]
    print(f"=== {est} {time.strftime('%H:%M')} | dev {len(C['dev'])} | rótulos {K}", flush=True)
    if est == "baratos":
        for n, g, c, f in sm.barato(C):
            sm.registra(C, n, g, c, f, reps=1)
    elif est == "caros":
        for n, g, c, f in sm.caro():
            try:
                sm.registra(C, n, g, c, f)
            except Exception as e:
                print(f"{n} FALHOU: {type(e).__name__}: {str(e)[:300]}", flush=True); cl.libera()
    elif est == "decisao":
        decisao(C)
    elif est == "llm":
        for nome, tag in SLMS:
            for versao, f in [("estático", estatico), ("dinâmico (kNN)", dinamico)]:
                try:
                    sm.registra(C, f"{nome} few-shot {versao}", "7. LLM e decisão", 5, f(tag))
                except Exception as e:
                    print(f"{nome} {versao} FALHOU: {type(e).__name__}: {str(e)[:300]}", flush=True)
            o = C.pop(("ollama", tag), None)
            if o is not None:
                o.descarrega()
            cl.libera()
    elif est == "ranking":
        ranking(C)
