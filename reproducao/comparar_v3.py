"""Compara a v3 (muitos exemplos, 4 dobras sem vazamento) com as 4 variantes da v2 nos mesmos 224 itens."""
import json, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import binomtest
import analisar_calibracao as an
from chat_lotes import ids_opacos
import v3_muitos_exemplos as v3

P = ["claude", "chatgpt", "gemini"]
SIG = {"Product Engineering": "PE", "Development Environment": "DE", "Program Constraints": "PC"}


def v2(cfg):
    parts = [an.carregar(f"v2_{cfg}_{p}") for p in ("dev", "reserva")]
    return pd.concat(parts).sort_index()


def v3df():
    op = ids_opacos().set_index("rid")["id"]
    g = v3.tudo().set_index("id")
    linhas = {}
    for k in range(1, v3.K + 1):
        for arq in (v3.CAL / f"v3_MS_f{k}" / "respostas").glob("*_lote_*.txt"):
            m = arq.name.split("_")[0]
            for l in arq.read_text().splitlines():
                o = json.loads(l)
                linhas.setdefault(op[o["id"]], {})[f"{m}_classe"] = o["classe"]
    df = pd.DataFrame.from_dict(linhas, orient="index").sort_index()
    df["gold_classe"] = g.loc[df.index, "classe"]
    df["voto_classe"] = df.apply(lambda r: an.voto(r, P), axis=1)
    return df


def mcnemar(a_ok, b_ok):
    b = int(((~a_ok) & b_ok).sum()); c = int((a_ok & (~b_ok)).sum())
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def boot_ci(ok, n=4000, seed=1):
    r = np.random.default_rng(seed)
    x = np.array(ok, float)
    m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


if __name__ == "__main__":
    d3 = v3df()
    vs = {c: v2(c) for c in ["F1O1", "F1O2", "F2O1", "F2O2"]}
    for _, d in vs.items():
        d["voto_classe"] = d.apply(lambda r: an.voto(r, P), axis=1)
    idx = d3.index
    print(f"{'modelo':8s} {'v3':>6s} {'IC95%':>14s} | acc v2 por variante (F1O1 F1O2 F2O1 F2O2) | melhor v2 | b/c/p vs melhor")
    for m in P + ["voto"]:
        col = f"{m}_classe"
        ok3 = (d3[col] == d3.gold_classe)
        lo, hi = boot_ci(ok3.values)
        accs = {c: (d.loc[idx, col].fillna("x") == d.loc[idx, "gold_classe"]) for c, d in vs.items()}
        best = max(accs, key=lambda c: accs[c].mean())
        b, c_, p = mcnemar(accs[best].values, ok3.values)
        print(f"{m:8s} {ok3.mean():.3f} [{lo:.3f},{hi:.3f}] | " + " ".join(f"{accs[c].mean():.3f}" for c in vs) +
              f" | {best} {accs[best].mean():.3f} | {b}/{c_} p={p:.3f}")
    # F1-macro e matriz de confusão do voto v3
    print("\nF1-macro v3:", {m: round(an.f1m(d3.gold_classe, d3[f'{m}_classe']), 3) for m in P + ['voto']})
    cm = pd.crosstab(d3.gold_classe.map(SIG), d3.voto_classe.map(SIG), rownames=["gold"], colnames=["voto v3"])
    print(cm)
    rec = {k: round(((d3.gold_classe.map(SIG) == k) & (d3.voto_classe.map(SIG) == k)).sum() / (d3.gold_classe.map(SIG) == k).sum(), 3) for k in ["PE", "DE", "PC"]}
    print("recall por classe (voto v3):", rec)
    # erros que os 3 modelos compartilham
    todos_err = d3[[ (d3[f"{m}_classe"] != d3.gold_classe) for m in P ][0] & (d3["chatgpt_classe"] != d3.gold_classe) & (d3["gemini_classe"] != d3.gold_classe)]
    print("itens errados pelos 3 modelos:", len(todos_err), "de", len(d3))
