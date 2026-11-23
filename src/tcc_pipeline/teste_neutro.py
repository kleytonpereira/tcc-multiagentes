"""Avaliacao unica dos motores selados contra o rotulo humano. So imprime e grava agregados.

Ordem obrigatoria: gabarito valido -> hash do gabarito gravado -> selos conferidos -> so entao abre as predicoes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .analista.base import CLASSES
from .avaliacao import wilson
from .metricas import mcnemar_exato, resumo

SIGLAS = {"PE": CLASSES[0], "DE": CLASSES[1], "PC": CLASSES[2]}
VERDADEIRO, FALSO = {"true", "sim", "s", "1", "verdadeiro"}, {"false", "nao", "não", "n", "0", "falso"}
ARQ_PREDICOES = "predicoes_teste_neutro_SELADO.csv"


class ErroTesteNeutro(ValueError):
    pass


def pastas_seladas(final: Path) -> dict[tuple[str, str], Path]:
    """Onde cada motor foi selado. So caminhos: nada e aberto aqui."""
    m = final / "motores"
    return {("pt", "e5_logreg"): final, ("pt", "serafim335_logreg"): m / "serafim335_logreg", ("pt", "tfidf_svm"): m / "tfidf_svm",
            ("pt", "qwen3_dinamico"): m / "qwen3_8b_dinamico", ("en", "e5_logreg"): final / "en" / "e5_logreg",
            ("en", "tfidf_svm"): final / "en" / "tfidf_svm", ("en", "qwen3_dinamico"): final / "en" / "qwen3_dinamico"}


def _classe(v: str) -> str | None:
    v = v.strip()
    if v.upper() in SIGLAS:
        return SIGLAS[v.upper()]
    return next((c for c in CLASSES if c.lower() == v.lower()), None)


def carregar_gabarito(caminho: Path, rids_validos: set[str]) -> pd.DataFrame:
    """Valida o arquivo do aluno. Devolve rid, incluir e classe, so das linhas rotuladas."""
    g = pd.read_csv(caminho, dtype=str).fillna("")
    faltando = {"rid", "incluir", "classe"} - set(g.columns)
    if faltando:
        raise ErroTesteNeutro(f"gabarito sem as colunas {sorted(faltando)}. Se o CSV veio com ponto e vírgula, exporte pelo Google Planilhas")
    g["rid"] = g.rid.str.strip()
    fora = set(g.rid) - rids_validos
    if fora:
        raise ErroTesteNeutro(f"{len(fora)} rids fora dos 100 do teste neutro")
    if g.rid.duplicated().any():
        raise ErroTesteNeutro("rids repetidos no gabarito")
    g = g[g.incluir.str.strip() != ""].copy()
    v = g.incluir.str.strip().str.lower()
    if not v.isin(VERDADEIRO | FALSO).all():
        raise ErroTesteNeutro("valores inválidos em 'incluir'")
    g["incluir"] = v.isin(VERDADEIRO)
    g["classe"] = g.classe.map(_classe)
    if g[g.incluir].classe.isna().any():
        raise ErroTesteNeutro(f"{int(g[g.incluir].classe.isna().sum())} itens incluídos sem classe válida")
    return g[["rid", "incluir", "classe"]]


def sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def conferir_selos(pastas: dict[tuple[str, str], Path]) -> None:
    """Confere o hash de cada arquivo selado sem interpretar o conteudo. Selo quebrado invalida o teste."""
    for chave, p in pastas.items():
        esperado = (p / "SELO.txt").read_text().split()[0]
        if sha256(p / ARQ_PREDICOES) != esperado:
            raise ErroTesteNeutro(f"selo quebrado em {chave}: as predições mudaram depois de seladas")


def avaliar(gabarito: pd.DataFrame, pastas: dict[tuple[str, str], Path]) -> dict:
    conferir_selos(pastas)
    inc = gabarito[gabarito.incluir]
    res = dict(rotulados=len(gabarito), incluidos=len(inc), motores={})
    preds = {}
    for chave, p in pastas.items():
        d = inc.merge(pd.read_csv(p / ARQ_PREDICOES)[["rid", "classe"]].rename(columns={"classe": "pred"}), on="rid", how="left")
        if d.pred.isna().any():
            raise ErroTesteNeutro(f"{chave} sem predição para {int(d.pred.isna().sum())} itens")
        preds[chave] = d
        res["motores"][f"{chave[0]}/{chave[1]}"] = resumo(d.classe, d.pred, CLASSES)
    res["mcnemar_contra_e5"] = {}
    for idioma in ("pt", "en"):
        base = preds[(idioma, "e5_logreg")]
        for chave, d in preds.items():
            if chave[0] == idioma and chave[1] != "e5_logreg":
                res["mcnemar_contra_e5"][f"{idioma}/{chave[1]}"] = mcnemar_exato(d.classe, base.pred, d.pred)
    return res


def avaliar_voto(gabarito: pd.DataFrame, votos: pd.DataFrame) -> dict:
    """Voto e cada modelo contra o humano: inclusao em todos os rotulados, classe nos que o humano incluiu. So agregados."""
    d = gabarito.merge(votos, on="rid", how="left")
    v = d.voto_incluir.astype(str).str.strip().str.lower().isin(VERDADEIRO)
    vp = int((v & d.incluir).sum())
    res = dict(rotulados=len(d), incluidos_humano=int(d.incluir.sum()), incluidos_voto=int(v.sum()),
               inclusao=dict(acuracia=float((v == d.incluir).mean()), precisao=vp / max(int(v.sum()), 1), revocacao=vp / max(int(d.incluir.sum()), 1)),
               classe={}, por_acordo={})
    inc = d[d.incluir]
    for nome, coluna in dict(voto="voto_classe", claude="claude_classe", chatgpt="chatgpt_classe", gemini="gemini_classe").items():
        x = inc[inc[coluna].map(lambda c: isinstance(c, str) and _classe(c) is not None)]
        if len(x):
            res["classe"][nome] = resumo(x.classe, x[coluna].map(_classe), CLASSES)
    for acordo, g in inc.groupby("acordo_classe"):
        ok = int((g.classe == g.voto_classe.map(lambda c: _classe(str(c)))).sum())
        lo, hi = wilson(ok, len(g))
        res["por_acordo"][str(acordo)] = dict(n=len(g), acertos=ok, acerto=ok / len(g), ic_lo=lo, ic_hi=hi)
    return res
