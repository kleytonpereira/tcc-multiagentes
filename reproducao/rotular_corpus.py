"""Rotulagem do corpus sem rótulo SEI com o prompt v3 (many-shot) pelas interfaces de conversa.

Fontes desta etapa: PERIL (216) + McConnell (110) = 326 itens curtos. LLIS fica para outra etapa.
Exemplos no contexto: os 230 do Garcia (todos). IDs opacos R501..., ordem embaralhada (seed 13),
para que nem ID nem ordem revelem fonte ou categoria.

  python rotular_corpus.py gerar
  python rotular_corpus.py salvar --lote 1 --modelo claude --compacto "R501|1||0|DE|Work Environment;..."
  python rotular_corpus.py salvar --lote 1 --modelo claude --arquivo resposta.txt   (JSON bruto do chat)
  python rotular_corpus.py consolidar        -> rotulagem_corpus/corpus_rotulado.csv + resumo.md
  --etapa llis | llis_integral  (llis_integral: T3, texto integral, teto TETO_PAL, lote por ORCAMENTO)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "prompts"))
sys.path.insert(0, str(AQUI))
import prompt_builder as pb  # noqa: E402
import v3_muitos_exemplos as v3  # noqa: E402

DS = AQUI / "datasets-sei"
OUT = AQUI / "rotulagem_corpus"
MODELOS = ("claude", "chatgpt", "gemini")
LOTE = 28
SIG = {"PE": pb.PE, "DE": pb.DE, "PC": pb.PC}
SIGLA = {v: k for k, v in SIG.items()}


ETAPA = "curto"
MAX_PAL = 90  # LLIS: texto truncado a 90 palavras (registrado no mapa)
# llis_integral (T3, 18/10/2026): reclassifica com o texto integral os LLIS que passaram de MAX_PAL.
# Mesmo rid da etapa llis. Lote montado por orçamento de caracteres da mensagem inteira (prompt v3 +
# 230 exemplos ≈ 29,8 mil caracteres fixos; lotes de ~46 mil já passaram nos três chats).
TETO_PAL = 1500       # teto de palavras por item; acima disso corta com "[...]" (coluna cortado_teto)
ORCAMENTO = 48000     # caracteres por mensagem
MAX_ITENS = 40        # no máximo o tamanho de lote da etapa llis


def texto_llis(r) -> str:
    return " ".join((str(r["titulo"]).strip().rstrip(".") + ". " + str(r["licao"])).split())


def corpus() -> pd.DataFrame:
    arq = OUT / "mapa_ids.csv"
    if arq.exists():
        return pd.read_csv(arq)
    if ETAPA == "llis_integral":
        ant = pd.read_csv(AQUI / "rotulagem_llis" / "mapa_ids.csv")
        ant = ant[ant["n_pal_original"] > MAX_PAL]
        l = pd.read_csv(DS / "llis_bruto.csv")
        integral = {str(r["id"]): texto_llis(r) for _, r in l.iterrows()}
        linhas = []
        for r in ant.itertuples():  # mantém a ordem embaralhada da etapa llis
            pal = integral[str(r.categoria_origem)].split()
            cortado = len(pal) > TETO_PAL
            tx = " ".join(pal[:TETO_PAL]) + " [...]" if cortado else " ".join(pal)
            linhas.append({"rid": r.rid, "fonte": "llis", "categoria_origem": r.categoria_origem, "texto": tx,
                           "n_pal_original": r.n_pal_original, "n_pal_enviado": min(len(pal), TETO_PAL),
                           "cortado_teto": cortado, "teto_pal": TETO_PAL})
        df = pd.DataFrame(linhas)
        OUT.mkdir(exist_ok=True)
        df.to_csv(arq, index=False)
        return df
    if ETAPA == "llis":
        l = pd.read_csv(DS / "llis_bruto.csv")
        def corta(r):
            tx = texto_llis(r)
            pal = tx.split()
            return (" ".join(pal[:MAX_PAL]) + " [...]") if len(pal) > MAX_PAL else tx
        df = pd.DataFrame({"fonte": "llis", "categoria_origem": l["id"].astype(str), "texto": [corta(r) for _, r in l.iterrows()],
                           "n_pal_original": l["n_pal"]})
        ordem = list(range(len(df)))
        random.Random(13).shuffle(ordem)
        df = df.iloc[ordem].reset_index(drop=True)
        df.insert(0, "rid", [f"R{1001 + i}" for i in range(len(df))])
        OUT.mkdir(exist_ok=True)
        df.to_csv(arq, index=False)
        return df
    p = pd.read_csv(DS / "peril_uniao_3edicoes.csv")
    m = pd.read_csv(DS / "mcconnell_110_riscos.csv")
    df = pd.concat([
        pd.DataFrame({"fonte": "peril_" + p["ed"], "categoria_origem": p["categoria"], "texto": p["caso"]}),
        pd.DataFrame({"fonte": "mcconnell", "categoria_origem": m["categoria"], "texto": m["risco"]}),
    ], ignore_index=True)
    df["texto"] = df["texto"].map(lambda t: " ".join(str(t).split()))
    ordem = list(range(len(df)))
    random.Random(13).shuffle(ordem)
    df = df.iloc[ordem].reset_index(drop=True)
    df.insert(0, "rid", [f"R{501 + i}" for i in range(len(df))])
    OUT.mkdir(exist_ok=True)
    df.to_csv(arq, index=False)
    return df


def gerar():
    df = corpus()
    garcia = v3.tudo()
    (OUT / "lotes").mkdir(exist_ok=True)
    (OUT / "respostas").mkdir(exist_ok=True)
    n = 0
    if ETAPA == "llis_integral":
        lotes, atual = [], []
        for r in df.itertuples():
            cand = atual + [(r.rid, r.texto)]
            if atual and (len(cand) > MAX_ITENS or len(v3.mensagem(garcia, set(), cand)) > ORCAMENTO):
                lotes.append(atual)
                cand = [(r.rid, r.texto)]
            atual = cand
        lotes.append(atual)
        tam = []
        for n, lote in enumerate(lotes, 1):
            txt = v3.mensagem(garcia, set(), lote)
            (OUT / "lotes" / f"lote_{n:02d}.txt").write_text(txt, encoding="utf-8")
            tam.append((n, len(lote), len(txt)))
        pd.DataFrame(tam, columns=["lote", "itens", "caracteres"]).to_csv(OUT / "lotes" / "tamanhos.csv", index=False)
        print(f"{len(df)} itens, {n} lotes em {OUT}; maior lote {max(t[2] for t in tam)} caracteres")
        return
    for ini in range(0, len(df), LOTE):
        n += 1
        lote = [(r.rid, r.texto) for r in df.iloc[ini:ini + LOTE].itertuples()]
        (OUT / "lotes" / f"lote_{n:02d}.txt").write_text(v3.mensagem(garcia, set(), lote), encoding="utf-8")
    print(f"{len(df)} itens, {n} lotes em {OUT}")


EL = {"Rq": "Requirements", "Ds": "Design", "CU": "Code and Unit Test", "IT": "Integration and Test",
      "ES": "Engineering Specialties", "DP": "Development Process", "DS": "Development System",
      "MP": "Management Process", "MM": "Management Methods", "WE": "Work Environment",
      "Rs": "Resources", "Ct": "Contract", "PI": "Program Interfaces"}
MOT = {"f": "fora_escopo", "r": "so_recomendacao", "e": "so_efeito", "o": "sem_origem"}


def ler_json(arq):
    """Resposta do chat colada num arquivo como veio (uma linha JSON por enunciado; cercas ``` ignoradas).
    Grava os campos como vieram; erro de esquema fica para anomalias.txt."""
    linhas = []
    for l in Path(arq).read_text(encoding="utf-8").splitlines():
        l = l.strip().rstrip(",")
        if not l.startswith("{"):
            continue
        o = json.loads(l)
        rid = str(o["id"])
        linhas.append(json.dumps({"id": rid if rid.startswith("R") else "R" + rid, "incluir": bool(o["incluir"]),
                                  "motivo_exclusao": o.get("motivo_exclusao") or None,
                                  "multiplos_riscos": bool(o.get("multiplos_riscos")),
                                  "classe": SIG.get(o.get("classe"), o.get("classe")),
                                  "elemento": EL.get(o.get("elemento"), o.get("elemento"))}, ensure_ascii=False))
    return linhas


def salvar(lote, modelo, compacto, arquivo=None):
    """Aceita 'R501|1||0|DE|Work Environment;...', a forma curta '1001|0|f|1|PE|Ds;...'
    ou --arquivo com a resposta JSON bruta do chat."""
    linhas = ler_json(arquivo) if arquivo else []
    for reg in ([] if arquivo else compacto.strip().strip(";").split(";")):
        rid, inc, mot, multi, cl, el = reg.split("|")
        if rid.isdigit():
            rid = "R" + rid
        mot = MOT.get(mot, mot)
        el = EL.get(el, el)
        linhas.append(json.dumps({"id": rid, "incluir": inc == "1", "motivo_exclusao": mot or None,
                                  "multiplos_riscos": multi == "1", "classe": SIG.get(cl, cl),
                                  "elemento": el}, ensure_ascii=False))
    esp = set(__import__("re").findall(r'<enunciado id="(R\d+)"', (OUT / "lotes" / f"lote_{lote:02d}.txt").read_text()))
    obt = {json.loads(x)["id"] for x in linhas}
    if esp != obt:
        sys.exit(f"IDs divergem: faltam {sorted(esp - obt)} sobram {sorted(obt - esp)}")
    arq = OUT / "respostas" / f"{modelo}_lote_{lote:02d}.txt"
    arq.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    if arquivo:  # guarda a resposta bruta, como veio do chat
        (OUT / "brutas").mkdir(exist_ok=True)
        (OUT / "brutas" / f"{modelo}_lote_{lote:02d}.txt").write_text(Path(arquivo).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"{arq.name}: {len(linhas)} linhas")


def carregar_respostas():
    pred = {m: {} for m in MODELOS}
    for arq in sorted((OUT / "respostas").glob("*_lote_*.txt")):
        m = arq.name.split("_")[0]
        for l in arq.read_text().splitlines():
            if l.strip():
                o = json.loads(l)
                pred[m][o["id"]] = o
    return pred


def status():
    n = (len(corpus()) + LOTE - 1) // LOTE
    if ETAPA == "llis_integral":
        n = len(list((OUT / "lotes").glob("lote_*.txt")))
    falta = []
    for m in MODELOS:
        ok = [i for i in range(1, n + 1) if (OUT / "respostas" / f"{m}_lote_{i:02d}.txt").exists()]
        fal = [i for i in range(1, n + 1) if i not in ok]
        print(f"{m:8s} {len(ok)}/{n} lotes gravados; faltam: {fal}")
        falta += [(m, i) for i in fal]
    print("total pendente:", len(falta))


def consolidar():
    df = corpus()
    pred = carregar_respostas()
    linhas = []
    for r in df.itertuples():
        row = {"rid": r.rid, "fonte": r.fonte, "categoria_origem": r.categoria_origem, "texto": r.texto}
        cls, inc = [], []
        for m in MODELOS:
            o = pred[m].get(r.rid)
            row[f"{m}_incluir"] = None if o is None else o["incluir"]
            row[f"{m}_motivo"] = None if o is None else o["motivo_exclusao"]
            row[f"{m}_classe"] = None if o is None else SIGLA.get(o["classe"], o["classe"])
            row[f"{m}_elemento"] = None if o is None else o["elemento"]
            if o is not None:
                cls.append(row[f"{m}_classe"])
                inc.append(o["incluir"])
        if len(cls) == len(MODELOS):
            c, k = Counter(cls).most_common(1)[0]
            row["voto_classe"] = c if k >= 2 else None
            row["acordo_classe"] = "3/3" if k == 3 else ("2/3" if k == 2 else "1/1/1")
            ci, ki = Counter(inc).most_common(1)[0]
            row["voto_incluir"] = ci
            row["acordo_incluir"] = "3/3" if ki == 3 else "2/3"
            els = [row[f"{m}_elemento"] for m in MODELOS if row[f"{m}_classe"] == row["voto_classe"]]
            row["voto_elemento"] = Counter(els).most_common(1)[0][0] if els and row["voto_classe"] else None
            row["revisar"] = row["voto_classe"] is None or k < 3 or ki < 3
        linhas.append(row)
    res = pd.DataFrame(linhas)
    res.to_csv(OUT / "corpus_rotulado.csv", index=False)
    done = res["voto_classe"].notna() | res.get("acordo_classe", pd.Series(dtype=str)).notna()
    n = int(res["acordo_classe"].notna().sum()) if "acordo_classe" in res else 0
    L = [f"# Resumo da rotulagem do corpus (prompt v3)", "", f"Itens no mapa: {len(res)}; com os 3 rótulos: {n}.", ""]
    if n:
        r = res[res["acordo_classe"].notna()]
        L += ["## Acordo de classe entre os 3 modelos", "", r["acordo_classe"].value_counts().to_string(), "",
              "## Voto de classe", "", r["voto_classe"].value_counts(dropna=False).to_string(), "",
              "## Inclusão (C1-C3), voto majoritário", "", r["voto_incluir"].value_counts().to_string(), "",
              "## Por fonte: incluídos / total", ""]
        for f, g in r.groupby("fonte"):
            L.append(f"- {f}: {int(g['voto_incluir'].sum())}/{len(g)}")
        L += ["", f"Itens a revisar (sem unanimidade em classe ou inclusão): {int(r['revisar'].sum())}", ""]
    (OUT / "resumo.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("acao", choices=["gerar", "salvar", "consolidar", "status"])
    ap.add_argument("--lote", type=int)
    ap.add_argument("--modelo")
    ap.add_argument("--compacto")
    ap.add_argument("--arquivo", help="resposta JSON bruta do chat (alternativa a --compacto)")
    ap.add_argument("--etapa", choices=["curto", "llis", "llis_integral"], default="curto")
    a = ap.parse_args()
    if a.etapa == "llis":
        ETAPA = "llis"
        OUT = AQUI / "rotulagem_llis"
        LOTE = 40
    elif a.etapa == "llis_integral":
        ETAPA = "llis_integral"
        OUT = AQUI / "rotulagem_llis_integral"
        LOTE = MAX_ITENS
    if a.acao == "gerar":
        gerar()
    elif a.acao == "salvar":
        salvar(a.lote, a.modelo, a.compacto, a.arquivo)
    elif a.acao == "status":
        status()
    else:
        consolidar()
