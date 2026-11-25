"""Análise da calibração do prompt nos itens do Garcia.

Lê calibracao/<versao>_<config>/{claude,openai,gemini}.jsonl e reporta:
- acurácia e F1-macro por modelo e do voto majoritário (classe), com IC bootstrap
- matriz de confusão; acurácia de elemento; erros do voto majoritário
- comportamento do filtro (incluir, motivo, múltiplos riscos) — só descritivo:
  o Garcia não tem gabarito de filtro
- α de Krippendorff entre os 3 modelos (reliability, não validity)
- teto imposto pelo ruído do gabarito (quase-duplicatas com rótulos diferentes)
- faixa entre formatos e ordens (Sclar et al., 2024)

Partição: os 224 itens avaliados são divididos 50/50, estratificado por classe
(semente 42), em DEV (onde se olha os erros para ajustar o prompt) e RESERVA
(só medida). A diferença DEV x RESERVA mostra quanto o ajuste superajustou.

Uso:
  python analisar_calibracao.py v1_F1O1                 # uma configuração
  python analisar_calibracao.py v1_F1O1 v1_F1O2 v1_F2O1 v1_F2O2 --faixa
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "prompts"))
import prompt_builder as pb  # noqa: E402

CAL = AQUI / "calibracao"
CLASSES = [pb.PE, pb.DE, pb.PC]
SIGLA = {pb.PE: "PE", pb.DE: "DE", pb.PC: "PC", "sem_maioria": "--"}
PROVS = ["claude", "openai", "chatgpt", "gemini"]  # ordem de exibição; outros entram depois


def provedores(pasta: Path) -> list[str]:
    achados = [p.stem for p in pasta.glob("*.jsonl")]
    return [p for p in PROVS if p in achados] + sorted(set(achados) - set(PROVS))


# --------------------------------------------------------------------------
def particao(_itens=None) -> pd.Series:
    """Partição fixa sobre os 224 itens avaliáveis (independe da rodada)."""
    from rotular_llm import carregar_itens
    itens = carregar_itens()
    arq = CAL / "particao_dev_reserva.csv"
    if arq.exists():
        return pd.read_csv(arq).set_index("id")["parte"]
    dev, _ = train_test_split(itens["id"], test_size=0.5, stratify=itens["classe"], random_state=42)
    p = pd.Series("reserva", index=itens["id"], name="parte")
    p[dev.values] = "dev"
    CAL.mkdir(exist_ok=True)
    p.rename_axis("id").reset_index().to_csv(arq, index=False)
    return p


def norm(t: str) -> str:
    return re.sub(r"[^a-z ]", "", t.lower().replace("​", "")).strip()


def teto_ruido(itens: pd.DataFrame, limiar=0.85):
    """Grupos de quase-duplicatas; teto = soma do rótulo mais frequente em cada grupo."""
    textos = [norm(t) for t in itens["texto"]]
    n = len(textos)
    pai = list(range(n))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if SequenceMatcher(None, textos[i], textos[j]).ratio() >= limiar:
                pai[raiz(i)] = raiz(j)
    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(i)
    gold = itens["classe"].tolist()
    conflitos = []
    acertaveis = 0
    for g in grupos.values():
        c = Counter(gold[i] for i in g)
        acertaveis += c.most_common(1)[0][1]
        if len(c) > 1:
            conflitos.append([(int(itens.iloc[i]["id"]), itens.iloc[i]["texto"], SIGLA[gold[i]]) for i in g])
    multi = sum(1 for g in grupos.values() if len(g) > 1)
    return acertaveis / n, multi, conflitos


def carregar(run: str) -> pd.DataFrame:
    pasta = CAL / run
    tabs = []
    for p in provedores(pasta):
        arq = pasta / f"{p}.jsonl"
        recs = {}
        for linha in arq.read_text(encoding="utf-8").splitlines():
            r = json.loads(linha)
            if r["id"] not in recs or recs[r["id"]].get("erro"):  # fica com o último válido
                recs[r["id"]] = r
        rows = []
        for r in recs.values():
            s = r.get("saida") or {}
            ok = r.get("erro") is None and bool(s)
            rows.append({"id": r["id"], f"{p}_classe": s.get("classe") if ok else None,
                         f"{p}_elemento": s.get("elemento") if ok else None,
                         f"{p}_incluir": s.get("incluir") if ok else None,
                         f"{p}_motivo": s.get("motivo_exclusao") if ok else None,
                         f"{p}_multi": s.get("multiplos_riscos") if ok else None,
                         f"{p}_primeiro": r.get("decisao_primeiro"),
                         f"{p}_erro": r.get("erro"), f"{p}_snap": r.get("modelo_snapshot"),
                         f"{p}_uso": r.get("uso"), "texto": r["texto"],
                         "gold_classe": r["gold_classe"], "gold_elemento": r["gold_elemento"]})
        tabs.append(pd.DataFrame(rows).set_index("id"))
    if not tabs:
        sys.exit(f"nada em {pasta}")
    df = tabs[0]
    for t in tabs[1:]:
        df = df.join(t.drop(columns=["texto", "gold_classe", "gold_elemento"]), how="outer")
    return df.sort_index()


def voto(row, provs):
    votos = [row[f"{p}_classe"] for p in provs if pd.notna(row.get(f"{p}_classe"))]
    if not votos:
        return "sem_maioria"
    lab, n = Counter(votos).most_common(1)[0]
    return lab if n > len(votos) / 2 else "sem_maioria"


def bootstrap_ic(y, yhat, f, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, yhat = np.asarray(y), np.asarray(yhat)
    vals = [f(y[i], yhat[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return np.percentile(vals, [2.5, 97.5])


def f1m(y, yhat):
    return f1_score(y, yhat, labels=CLASSES, average="macro", zero_division=0)


def metricas(y, yhat):
    y, yhat = list(y), list(yhat)
    acc = accuracy_score(y, yhat)
    f1 = f1m(y, yhat)
    lo, hi = bootstrap_ic(y, yhat, f1m)
    return acc, f1, lo, hi


def matriz_md(y, yhat, titulo):
    labs = CLASSES + (["sem_maioria"] if "sem_maioria" in set(yhat) else [])
    m = confusion_matrix(y, yhat, labels=labs)
    cab = "| gabarito \\ previsto | " + " | ".join(SIGLA[l] for l in labs) + " | recall |"
    L = [f"**{titulo}**", "", cab, "|" + "---|" * (len(labs) + 2)]
    for i, l in enumerate(CLASSES):
        tot = m[i].sum()
        L.append(f"| {SIGLA[l]} | " + " | ".join(str(v) for v in m[i]) + f" | {m[i][i] / tot:.2f} |")
    return "\n".join(L)


def krippendorff_alpha(df, provs, campo):
    import krippendorff
    mapa = {}
    dados = []
    for p in provs:
        linha = []
        for v in df[f"{p}_{campo}"]:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                linha.append(np.nan)
            else:
                linha.append(mapa.setdefault(str(v), len(mapa)))
        dados.append(linha)
    return krippendorff.alpha(reliability_data=np.array(dados, dtype=float), level_of_measurement="nominal")


def custo(df, provs):
    import rotular_llm as rl
    tot = {}
    for p in provs:
        if p not in rl.MODELOS or df[f"{p}_uso"].dropna().empty:
            continue  # chat gratuito: sem contagem de tokens
        pr = rl.MODELOS[p]["preco"]
        c = 0.0
        for u in df[f"{p}_uso"].dropna():
            c += (u["in"] * pr["in"] + u["cache_read"] * pr["cache_read"]
                  + u["cache_write"] * pr["cache_write"] + u["out"] * pr["out"]) / 1e6
        tot[p] = c
    return tot


# --------------------------------------------------------------------------
def relatorio(run: str) -> tuple[str, dict]:
    df = carregar(run)
    provs = provedores(CAL / run)
    itens = df.reset_index()[["id", "texto"]].assign(classe=df["gold_classe"].values)
    df["parte"] = particao().reindex(df.index).values
    df["voto_classe"] = df.apply(lambda r: voto(r, provs), axis=1)

    L = [f"# Calibração — {run}", "",
         f"Itens avaliados: {len(df)} (6 exemplos do prompt excluídos). "
         f"DEV = {int((df.parte == 'dev').sum())}, RESERVA = {int((df.parte == 'reserva').sum())}.", ""]
    snaps = {p: sorted(df[f"{p}_snap"].dropna().unique()) for p in provs}
    L += ["Snapshots: " + "; ".join(f"{p} = {', '.join(map(str, s))}" for p, s in snaps.items()), ""]

    # --- validade técnica da saída
    L += ["## Saída", "", "| modelo | erros/JSON inválido | chave de decisão primeiro |", "|---|---|---|"]
    for p in provs:
        n_err = int(df[f"{p}_erro"].notna().sum())
        prim = df[f"{p}_primeiro"].dropna()
        L.append(f"| {p} | {n_err} | {prim.mean():.0%} |" if len(prim) else f"| {p} | {n_err} | – |")
    L.append("")

    # --- classe
    resumo = {}
    L += ["## Classe (3 classes)", "",
          "| modelo | acc todos | F1-macro todos [IC95 bootstrap] | acc DEV | acc RESERVA | F1 DEV | F1 RESERVA |",
          "|---|---|---|---|---|---|---|"]
    for p in provs + ["voto"]:
        col = f"{p}_classe" if p != "voto" else "voto_classe"
        sub = df[df[col].notna()]
        yhat = sub[col].fillna("sem_maioria")
        acc, f1, lo, hi = metricas(sub.gold_classe, yhat)
        d, r = sub[sub.parte == "dev"], sub[sub.parte == "reserva"]
        L.append(f"| {p} | {acc:.3f} | {f1:.3f} [{lo:.3f}–{hi:.3f}] | {accuracy_score(d.gold_classe, d[col]):.3f} | "
                 f"{accuracy_score(r.gold_classe, r[col]):.3f} | {f1m(d.gold_classe, d[col]):.3f} | "
                 f"{f1m(r.gold_classe, r[col]):.3f} |")
        resumo[p] = {"acc": acc, "f1": f1}
    sm = int((df.voto_classe == "sem_maioria").sum())
    L += ["", f"Voto majoritário sem maioria estrita: {sm} itens — contados como erro.", ""]
    acertos = {p: (df[f"{p}_classe"] == df.gold_classe) for p in provs}
    if len(provs) >= 2:
        todos = sum(a.astype(int) for a in acertos.values())
        k = len(provs)
        mesmo_erro = (todos == 0) & (df[[f"{p}_classe" for p in provs]].nunique(axis=1) == 1)
        L += [f"Acertos simultâneos: todos os {k} acertam {int((todos == k).sum())}, todos erram "
              f"{int((todos == 0).sum())} (destes, todos dão a MESMA classe errada: {int(mesmo_erro.sum())} "
              f"— erro correlacionado, Kim et al., 2025).", ""]

    L += ["### Matrizes de confusão (todos os itens)", ""]
    for p in provs + ["voto"]:
        col = f"{p}_classe" if p != "voto" else "voto_classe"
        sub = df[df[col].notna()]
        L += [matriz_md(sub.gold_classe, sub[col], p), ""]

    # --- reliability
    L += ["## Concordância entre modelos (reliability, não validity)", ""]
    if len(provs) >= 2:
        L += [f"- α de Krippendorff, classe: {krippendorff_alpha(df, provs, 'classe'):.3f}",
              f"- α de Krippendorff, incluir: {krippendorff_alpha(df, provs, 'incluir'):.3f}", ""]

    # --- elemento
    L += ["## Elemento (13; secundário, não é alvo de predição)", ""]
    for p in provs:
        sub = df[df[f"{p}_elemento"].notna()]
        coer = np.mean([e in pb.CLASSES[c]["elementos"] for c, e in zip(sub[f"{p}_classe"], sub[f"{p}_elemento"])])
        L.append(f"- {p}: acc elemento = {accuracy_score(sub.gold_elemento, sub[f'{p}_elemento']):.3f}; "
                 f"elemento coerente com a classe prevista = {coer:.0%}")
    L.append("")

    # --- filtro (descritivo)
    L += ["## Filtro (descritivo — o Garcia não tem gabarito de filtro)", "",
          "| modelo | incluir=true | so_efeito | so_recomendacao | sem_origem | fora_escopo | múltiplos riscos | incoerente* | acc classe se incluído | acc classe se excluído |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in provs:
        sub = df[df[f"{p}_incluir"].notna()]
        inc = sub[f"{p}_incluir"].astype(bool)
        mot = sub[f"{p}_motivo"].value_counts()
        incoer = int(((inc & sub[f"{p}_motivo"].notna()) | (~inc & sub[f"{p}_motivo"].isna())).sum())
        a_in = accuracy_score(sub[inc].gold_classe, sub[inc][f"{p}_classe"]) if inc.any() else float("nan")
        a_ex = accuracy_score(sub[~inc].gold_classe, sub[~inc][f"{p}_classe"]) if (~inc).any() else float("nan")
        L.append(f"| {p} | {inc.mean():.0%} | {mot.get('so_efeito', 0)} | {mot.get('so_recomendacao', 0)} | "
                 f"{mot.get('sem_origem', 0)} | {mot.get('fora_escopo', 0)} | {int(sub[f'{p}_multi'].astype(bool).sum())} | "
                 f"{incoer} | {a_in:.3f} (n={int(inc.sum())}) | {a_ex:.3f} (n={int((~inc).sum())}) |")
    L += ["", "\\* incluir=true com motivo preenchido, ou incluir=false sem motivo.", ""]

    # --- erros do voto (só DEV)
    dev = df[(df.parte == "dev") & (df.voto_classe != df.gold_classe)]
    L += [f"## Erros do voto majoritário na partição DEV ({len(dev)} itens)", "",
          "| id | enunciado | gabarito | " + " | ".join(provs) + " | voto |", "|---|---|---|" + "---|" * (len(provs) + 1)]
    for i, r in dev.iterrows():
        L.append(f"| {i} | {r.texto[:90]} | {SIGLA[r.gold_classe]}/{r.gold_elemento} | "
                 + " | ".join(SIGLA.get(r[f'{p}_classe'], '?') for p in provs) + f" | {SIGLA[r.voto_classe]} |")
    L.append("")

    # --- custo real
    c = custo(df, provs)
    if c:
        L += ["## Custo medido (tokens reportados pela API x preço)", "",
          "; ".join(f"{p} US$ {v:.2f}" for p, v in c.items()) + f"; total US$ {sum(c.values()):.2f}", ""]
    else:
        L += ["## Canal", "", "Chats gratuitos (sem API): sem controle de temperatura, snapshot ou prompt de "
              "sistema do produto. Nome do modelo exibido e modo de raciocínio por lote em registro.csv.", ""]
    return "\n".join(L), resumo


def faixa(runs, resumos):
    PROVS = sorted({p for r in resumos.values() for p in r} - {"voto"})
    L = ["# Faixa entre formatos e ordens (Sclar et al., 2024)", "",
         "| config | " + " | ".join(f"{p} acc / F1" for p in PROVS + ["voto"]) + " |",
         "|---|" + "---|" * (len(PROVS) + 1)]
    for run in runs:
        r = resumos[run]
        L.append(f"| {run} | " + " | ".join(f"{r[p]['acc']:.3f} / {r[p]['f1']:.3f}" if p in r else "–"
                                             for p in PROVS + ["voto"]) + " |")
    L.append("| **faixa (máx − mín)** | " + " | ".join(
        (lambda v: f"{min(v):.3f}–{max(v):.3f} (Δ {max(v) - min(v):.3f}) / " if v else "– / ")(
            [resumos[r][p]["acc"] for r in runs if p in resumos[r]])
        + (lambda v: f"Δ {max(v) - min(v):.3f}" if v else "–")([resumos[r][p]["f1"] for r in runs if p in resumos[r]])
        for p in PROVS + ["voto"]) + " |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--faixa", action="store_true")
    a = ap.parse_args()
    resumos = {}
    for run in a.runs:
        md, resumos[run] = relatorio(run)
        (CAL / run / "relatorio.md").write_text(md, encoding="utf-8")
        print(md, "\n")
    # teto pelo ruído do gabarito (independe do modelo)
    from rotular_llm import carregar_itens
    itens = carregar_itens()
    teto, multi, conflitos = teto_ruido(itens)
    T = [f"# Teto imposto pelo gabarito do Garcia", "",
         f"Grupos de quase-duplicatas (similaridade ≥ 0,85): {multi}. Grupos com rótulos conflitantes: {len(conflitos)}.",
         f"Acurácia máxima de um classificador que dá a mesma classe a textos quase iguais: **{teto:.3f}**.", ""]
    for g in conflitos:
        T.append("- " + " · ".join(f"[{i}] {t} → {s}" for i, t, s in g))
    (CAL / "teto_gabarito.md").write_text("\n".join(T), encoding="utf-8")
    print("\n".join(T))
    if a.faixa:
        f = faixa(a.runs, resumos)
        (CAL / f"faixa_{'_'.join(a.runs)}.md").write_text(f, encoding="utf-8")
        print("\n" + f)


if __name__ == "__main__":
    main()
