"""Metricas da avaliacao e a regra do limiar, com a mesma definicao da selecao."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, f1_score

GRADE = (.4, .5, .6, .7, .8, .9)
META, MIN_ITENS = 0.80, 30
SEED = 42


def f1_macro(y, p, rotulos) -> float:
    return float(f1_score(list(y), list(p), labels=rotulos, average="macro", zero_division=0))


def ic_f1(y, p, rotulos, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """IC95% por bootstrap sobre itens."""
    y, p = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
    rng = np.random.default_rng(seed)
    v = [f1_macro(y[i], p[i], rotulos) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def resumo(y, p, rotulos) -> dict:
    lo, hi = ic_f1(y, p, rotulos)
    y, p = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
    return dict(n=len(y), f1=f1_macro(y, p, rotulos), f1_lo=lo, f1_hi=hi, acc=float((y == p).mean()),
                kappa=float(cohen_kappa_score(list(y), list(p))))


def mcnemar_exato(y, pa, pb) -> dict:
    y, pa, pb = (np.asarray(x, dtype=object) for x in (y, pa, pb))
    a, b = int(((pa == y) & (pb != y)).sum()), int(((pa != y) & (pb == y)).sum())
    return dict(a_so=a, b_so=b, p=float(binomtest(a, a + b, .5).pvalue) if a + b else 1.0, n=len(y))


def curva(conf, ok, origem) -> list[dict]:
    out = []
    for t in GRADE:
        m, g = conf >= t, (conf >= t) & (origem == "garcia")
        out.append(dict(limiar=t, n=int(m.sum()), sem_revisao=float(m.mean()), concordancia=float(ok[m].mean()) if m.any() else None,
                        n_garcia=int(g.sum()), acerto_garcia=float(ok[g].mean()) if g.any() else None))
    return out


def limiar_por_meta(conf, ok) -> float | None:
    """Menor limiar da grade com concordancia >= META e pelo menos MIN_ITENS acima dele."""
    for t in GRADE:
        m = conf >= t
        if m.sum() >= MIN_ITENS and ok[m].mean() >= META:
            return t
    return None
