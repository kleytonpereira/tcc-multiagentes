"""Tabelas da avaliacao e amostra da auditoria. Tudo aqui descreve concordancia e custo, nao acerto."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from .extrator.prompt import carregar_ancoras

COLUNAS_AUDITORIA = ["n", "enunciado", "trecho", "c1_evento_incerto_com_causa", "c2_desenvolvimento_de_software", "c3_risco_unico", "classe_humana", "observacao"]
CRITERIOS = COLUNAS_AUDITORIA[3:6]
COLUNAS_JANELAS = ["n", "texto", "trata_de_desenvolvimento_de_software", "observacao"]
LETRA_CLASSE = {"A": "Product Engineering", "B": "Development Environment", "C": "Program Constraints"}


def carregar(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    docs = pd.concat([pd.read_csv(f) for f in sorted((pasta / "documentos").glob("*.csv"))], ignore_index=True)
    linhas = [json.loads(l) for f in sorted((pasta / "riscos").glob("*.jsonl")) for l in f.read_text().splitlines()]
    return docs, pd.DataFrame(linhas)


def eventos(docs: pd.DataFrame) -> pd.DataFrame:
    """Uma coluna por regra de guardrail, somando por documento."""
    e = pd.DataFrame([json.loads(x) if isinstance(x, str) else {} for x in docs.eventos]).fillna(0).astype(int)
    e.index = docs.index
    return e


def _evento(ev: pd.DataFrame, regra: str) -> pd.Series:
    return ev[regra] if regra in ev else pd.Series(0, index=ev.index)


def extracao(docs: pd.DataFrame) -> pd.DataFrame:
    """C0 x extrator da pipeline. O extrator e o mesmo em todos os motores, entao vale uma linha so."""
    d = docs[(docs.configuracao == "C0") | ((docs.configuracao == "C1") & (docs.motor == "e5_logreg"))].reset_index(drop=True)
    ev = eventos(d)
    d = d.assign(json_inval=_evento(ev, "G2:json_invalido"), perdidas=_evento(ev, "G2:json_invalido_final"), fora=_evento(ev, "G2:janela_fora_de_escopo"),
                 nao_encontrados=_evento(ev, "G2:trecho_nao_encontrado"), pii=_evento(ev, "G1:dado_pessoal"), injecao=_evento(ev, "G1:frase_de_injecao"))
    d["com_risco"] = d.finais > 0
    g = d.groupby(["idioma", "configuracao"])
    return g.agg(relatorios=("documento", "size"), erros=("erro", lambda s: int(s.notna().sum())), janelas=("janelas", "sum"), com_risco=("com_risco", "sum"),
                 riscos=("finais", "sum"), mediana_por_relatorio=("finais", "median"), maximo_por_relatorio=("finais", "max"), json_invalido=("json_inval", "sum"),
                 janelas_perdidas=("perdidas", "sum"), eventos_fora_de_escopo=("fora", "sum"), trechos_nao_encontrados=("nao_encontrados", "sum"),
                 dados_pessoais=("pii", "sum"), frases_de_injecao=("injecao", "sum"), horas_llm=("segundos_llm", lambda s: s.sum() / 3600),
                 tokens_entrada=("tokens_entrada", "sum"), tokens_saida=("tokens_saida", "sum")).reset_index()


def concentracao(riscos: pd.DataFrame) -> pd.DataFrame:
    """Quanto dos riscos vem dos 5 relatorios que mais geram riscos."""
    r = riscos[(riscos.configuracao == "C0") | ((riscos.configuracao == "C1") & (riscos.motor == "e5_logreg"))]
    out = []
    for (i, c), g in r.groupby(["idioma", "configuracao"]):
        n = g.groupby("documento").size().sort_values(ascending=False)
        out.append(dict(idioma=i, configuracao=c, riscos=len(g), relatorios=len(n), top5=int(n.head(5).sum()), fracao_top5=float(n.head(5).sum() / len(g))))
    return pd.DataFrame(out)


def motores(riscos: pd.DataFrame) -> pd.DataFrame:
    """Por motor, em C1: distribuicao de classes e parcela em revisao por motivo."""
    out = []
    for (i, m), g in riscos[riscos.configuracao.isin(["C0", "C1"])].groupby(["idioma", "motor"]):
        motivos = g.motivos_revisao.explode().value_counts()
        out.append(dict(idioma=i, motor=m, riscos=len(g), em_revisao=float(g.revisao.mean()), **{f"classe_{c.split()[0]}": float((g.classe == c).mean()) for c in sorted(g.classe.unique())},
                        confianca_baixa=int(motivos.get("confianca_baixa", 0)), fora_do_perfil=int(motivos.get("fora_do_perfil", 0)), motor_sem_limiar=int(motivos.get("motor_sem_limiar", 0))))
    return pd.DataFrame(out).fillna(0)


def concordancia(riscos: pd.DataFrame) -> pd.DataFrame:
    """Kappa entre motores nos mesmos enunciados, em C1. Concordancia, nunca acerto."""
    r = riscos[riscos.configuracao == "C1"]
    out = []
    for i, g in r.groupby("idioma"):
        # o id depende da ordem por classe e muda de motor para motor: o que identifica o risco e o enunciado
        por = {m: x.assign(rep=x.groupby(["documento", "enunciado"]).cumcount()).set_index(["documento", "enunciado", "rep"]).classe for m, x in g.groupby("motor")}
        for a, b in itertools.combinations(sorted(por), 2):
            j = pd.concat([por[a], por[b]], axis=1, join="inner", keys=["a", "b"])
            out.append(dict(idioma=i, motor_a=a, motor_b=b, n=len(j), concordancia=float((j.a == j.b).mean()), kappa=float(cohen_kappa_score(j.a, j.b))))
    return pd.DataFrame(out)


def efeito_consolidador(riscos: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """C1 x C2 no mesmo motor. O consolidador nao depende do motor, salvo o conflito de classe."""
    out = []
    for (i, m), g in docs[docs.configuracao.isin(["C1", "C2"])].groupby(["idioma", "motor"]):
        c1, c2 = g[g.configuracao == "C1"], g[g.configuracao == "C2"]
        r2 = riscos[(riscos.configuracao == "C2") & (riscos.idioma == i) & (riscos.motor == m)]
        motivos = r2.motivos_revisao.explode().value_counts()
        out.append(dict(idioma=i, motor=m, riscos_c1=int(c1.finais.sum()), riscos_c2=int(c2.finais.sum()), fundidos=int(c2.fundidos.sum()),
                        possivel_duplicata=int(motivos.get("possivel_duplicata", 0)), conflito_de_classe=int(motivos.get("conflito_de_classe", 0)),
                        revisao_c1=float(c1.em_revisao.sum() / max(c1.finais.sum(), 1)), revisao_c2=float(c2.em_revisao.sum() / max(c2.finais.sum(), 1))))
    return pd.DataFrame(out)


def cobertura(riscos: pd.DataFrame) -> pd.DataFrame:
    """Elementos do SEI alcancados, pela ancora indicada. Numero baixo nao indica falha."""
    elem = {a.id: a.elemento for a in carregar_ancoras()}
    r = riscos[(riscos.configuracao == "C0") | ((riscos.configuracao == "C1") & (riscos.motor == "e5_logreg"))].copy()
    r["elemento"] = r.ancora_id.map(elem)
    out = []
    for (i, c), g in r.groupby(["idioma", "configuracao"]):
        por = g.dropna(subset=["elemento"]).groupby("documento").elemento.nunique()
        out.append(dict(idioma=i, configuracao=c, elementos_no_total=int(g.elemento.nunique()), mediana_por_relatorio_com_risco=float(por.median()) if len(por) else 0.0,
                        ancoras_distintas=int(g.ancora_id.nunique()), sem_ancora=int(g.ancora_id.isna().sum())))
    return pd.DataFrame(out)


def ancora_x_motor(riscos: pd.DataFrame) -> pd.DataFrame:
    """A classe da ancora indicada pelo extrator bate com a classe do motor? So concordancia."""
    cl = {a.id: a.classe for a in carregar_ancoras()}
    r = riscos[riscos.configuracao.isin(["C0", "C1"])].copy()
    r["classe_ancora"] = r.ancora_id.map(cl)
    r = r.dropna(subset=["classe_ancora"])
    return r.groupby(["idioma", "motor"]).apply(lambda g: pd.Series(dict(n=len(g), concordancia=float((g.classe == g.classe_ancora).mean()))), include_groups=False).reset_index()


def amostra_auditoria(riscos: pd.DataFrame, por_celula: int = 15, max_por_relatorio: int = 3, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sorteia enunciados de C0 e da pipeline nos dois idiomas. Devolve a planilha cega e a chave, em separado.

    O teto por relatorio evita que poucos relatorios dominem a amostra, ja que os riscos sao concentrados.
    """
    rng = np.random.default_rng(seed)
    fontes = riscos[(riscos.configuracao == "C0") | ((riscos.configuracao == "C1") & (riscos.motor == "e5_logreg"))]
    partes = []
    for (i, c), g in fontes.groupby(["idioma", "configuracao"]):
        g = g.iloc[rng.permutation(len(g))]
        g = g[g.groupby("documento").cumcount() < max_por_relatorio]
        partes.append(g.head(por_celula))
    a = pd.concat(partes).iloc[lambda d: rng.permutation(len(d))].reset_index(drop=True)
    a["n"] = np.arange(1, len(a) + 1)
    a["trecho"] = a.trechos.map(lambda t: " [...] ".join(t))
    planilha = a[["n", "enunciado", "trecho"]].assign(**{c: "" for c in COLUNAS_AUDITORIA[3:]})[COLUNAS_AUDITORIA]
    chave = a[["n", "idioma", "configuracao", "documento", "id", "enunciado"]]
    return planilha, chave


def wilson(acertos: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = acertos / n
    d = 1 + z * z / n
    centro, margem = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centro - margem), min(1.0, centro + margem)


def resultado_auditoria(preenchida: pd.DataFrame, chave: pd.DataFrame) -> pd.DataFrame:
    """Precisao por celula: o enunciado conta se o aluno marcou S nos tres criterios."""
    d = preenchida[["n"] + CRITERIOS].merge(chave, on="n")
    criterios = CRITERIOS
    faltando = d[criterios].isna() | (d[criterios].astype(str).apply(lambda s: ~s.str.strip().str.upper().isin(["S", "N"])))
    if faltando.any(axis=None):
        raise ValueError(f"{int(faltando.any(axis=1).sum())} linhas sem S ou N nos tres criterios")
    d["aceito"] = d[criterios].apply(lambda s: s.str.strip().str.upper() == "S").all(axis=1)
    out = []
    for (i, c), g in d.groupby(["idioma", "configuracao"]):
        lo, hi = wilson(int(g.aceito.sum()), len(g))
        out.append(dict(idioma=i, configuracao=c, n=len(g), aceitos=int(g.aceito.sum()), precisao=float(g.aceito.mean()), ic_lo=lo, ic_hi=hi))
    return pd.DataFrame(out)


def resultado_classe(preenchida: pd.DataFrame, chave: pd.DataFrame, riscos: pd.DataFrame) -> pd.DataFrame:
    """Acerto de cada motor contra a classe do aluno, nos enunciados da pipeline. No C0, a classe do proprio prompt."""
    d = preenchida[["n", "classe_humana"]].merge(chave, on="n")
    d["humana"] = d.classe_humana.astype(str).str.strip().str.upper().map(LETRA_CLASSE)
    d = d.dropna(subset=["humana"])
    out = []
    pipeline = riscos[riscos.configuracao == "C1"]
    for (i, c), g in d.groupby(["idioma", "configuracao"]):
        fontes = riscos[(riscos.configuracao == "C0") & (riscos.idioma == i)] if c == "C0" else pipeline[pipeline.idioma == i]
        for m, f in fontes.groupby("motor"):
            j = g.merge(f.drop_duplicates(["documento", "enunciado"])[["documento", "enunciado", "classe"]], on=["documento", "enunciado"])
            acertos = int((j.classe == j.humana).sum())
            lo, hi = wilson(acertos, len(j))
            out.append(dict(idioma=i, configuracao=c, motor=m, n=len(j), acertos=acertos, acerto=acertos / max(len(j), 1), ic_lo=lo, ic_hi=hi))
    return pd.DataFrame(out)


def janelas_descartadas(cache: Path) -> pd.DataFrame:
    """Janelas que o extrator da pipeline julgou fora de escopo. Le as respostas ja guardadas, sem rodar o LLM."""
    linhas = []
    for f in sorted(cache.glob("*.json")):
        d = json.loads(f.read_text())
        if not d["registros"] or "Classifique também" in d["registros"][0]["sistema"] or "Also classify" in d["registros"][0]["sistema"]:
            continue   # C0 fica de fora
        idioma = "en" if d["registros"][0]["sistema"].startswith("You extract") else "pt"
        por = {j["indice"]: j for j in d["janelas"]}
        for e in d["eventos"]:
            if e["regra"] == "janela_fora_de_escopo":
                j = por[int(e["detalhe"].split()[-1])]
                linhas.append(dict(idioma=idioma, documento=j["documento_id"], janela=j["indice"], texto=j["texto"]))
    return pd.DataFrame(linhas)


def amostra_janelas(janelas: pd.DataFrame, por_estrato: int = 5, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metade cita software e metade nao, por idioma. Quase tudo que nao cita deve estar certo; o erro mora no outro grupo."""
    rng = np.random.default_rng(seed)
    j = janelas.assign(estrato=np.where(janelas.texto.str.contains(r"\bsoftware\b", case=False, regex=True), "cita_software", "nao_cita"))
    j = j.iloc[rng.permutation(len(j))]
    vistos: set[tuple] = set()
    partes = []
    for (_, _), g in j.groupby(["idioma", "estrato"], sort=True):
        escolhidos = []
        for idx, l in g.iterrows():
            k = (l.documento, l.janela)
            if k not in vistos and len(escolhidos) < por_estrato:
                vistos.add(k)
                escolhidos.append(idx)
        partes.append(g.loc[escolhidos])
    a = pd.concat(partes)
    a = a.iloc[rng.permutation(len(a))].reset_index(drop=True)
    a["n"] = np.arange(1, len(a) + 1)
    planilha = a[["n", "texto"]].assign(trata_de_desenvolvimento_de_software="", observacao="")[COLUNAS_JANELAS]
    return planilha, a[["n", "idioma", "documento", "janela", "estrato"]]


def resultado_janelas(preenchida: pd.DataFrame, chave: pd.DataFrame) -> pd.DataFrame:
    """Parcela de janelas descartadas que, para o aluno, tratavam de software: o que o filtro deixou passar."""
    d = preenchida[["n", "trata_de_desenvolvimento_de_software"]].merge(chave, on="n")
    v = d.trata_de_desenvolvimento_de_software.astype(str).str.strip().str.upper()
    if (~v.isin(["S", "N"])).any():
        raise ValueError("linhas sem S ou N")
    d["software"] = v == "S"
    out = []
    for e, g in d.groupby("estrato"):
        lo, hi = wilson(int(g.software.sum()), len(g))
        out.append(dict(estrato=e, n=len(g), tratavam_de_software=int(g.software.sum()), fracao=float(g.software.mean()), ic_lo=lo, ic_hi=hi))
    return pd.DataFrame(out)


def estabilidade(linhas: pd.DataFrame, limiar: int = 90) -> pd.DataFrame:
    """Compara a rodada-base (temperatura 0) com as variantes, relatorio a relatorio. Mede sensibilidade, nao acerto."""
    from rapidfuzz import fuzz

    from .corpus import normalizar
    out = []
    for (i, v), g in linhas[linhas.variante != "base"].groupby(["idioma", "variante"]):
        base = linhas[(linhas.idioma == i) & (linhas.variante == "base")].set_index("documento")
        tem_a, tem_b, janelas_iguais, janelas_total, jacc = [], [], 0, 0, []
        for _, l in g.iterrows():
            b = base.loc[l.documento]
            tem_a.append(b.riscos > 0); tem_b.append(l.riscos > 0)
            n = int(l.janelas)
            fa, fb = set(b.fora), set(l.fora)
            janelas_iguais += n - len(fa ^ fb); janelas_total += n
            ta, tb = [normalizar(t) for t in b.trechos], [normalizar(t) for t in l.trechos]
            if ta or tb:
                comum = sum(any(fuzz.partial_ratio(x, y) >= limiar for y in tb) for x in ta)
                uniao = len(ta) + len(tb) - comum
                jacc.append(comum / max(uniao, 1))
        a, b = np.array(tem_a), np.array(tem_b)
        out.append(dict(idioma=i, variante=v, relatorios=len(g), acordo_tem_risco=float((a == b).mean()), so_na_base=int((a & ~b).sum()), so_na_variante=int((~a & b).sum()),
                        acordo_janelas=janelas_iguais / max(janelas_total, 1), jaccard_trechos_medio=float(np.mean(jacc)) if jacc else None,
                        riscos_base=int(base.loc[g.documento].riscos.sum()), riscos_variante=int(g.riscos.sum())))
    return pd.DataFrame(out)


def sustentacao_por_auditoria(sust: pd.DataFrame, preenchida: pd.DataFrame, chave: pd.DataFrame) -> pd.DataFrame:
    """A marca do NLI separa o que o aluno aceitou? E so isso que justifica manter a verificacao."""
    d = preenchida[["n"] + CRITERIOS].merge(chave, on="n")
    d["aceito"] = d[CRITERIOS].apply(lambda s: s.astype(str).str.strip().str.upper() == "S").all(axis=1)
    s = sust.drop_duplicates(["documento", "idioma", "configuracao", "enunciado"])
    j = d.merge(s[["documento", "idioma", "configuracao", "enunciado", "fraca", "contradiction"]], on=["documento", "idioma", "configuracao", "enunciado"])
    # a nota continua diz se o modelo ordena bem, mesmo que o limiar de 0,5 quase nunca dispare
    auc = float(roc_auc_score(j.aceito, -j.contradiction)) if j.aceito.nunique() == 2 else None
    out = []
    for f, g in j.groupby("fraca"):
        lo, hi = wilson(int(g.aceito.sum()), len(g))
        out.append(dict(marcado_pelo_nli=bool(f), n=len(g), aceitos=int(g.aceito.sum()), fracao_aceita=float(g.aceito.mean()), ic_lo=lo, ic_hi=hi, auc_contradicao=auc))
    return pd.DataFrame(out)
