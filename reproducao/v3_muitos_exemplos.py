"""v3 — prompt v2 + TODOS os exemplos rotulados do Garcia fora da dobra avaliada (many-shot ICL).

Motivação: Agarwal et al. (NeurIPS 2024) mostram que com centenas de exemplos no contexto o ICL
chega perto do ajuste fino; Bertsch et al. (2025) idem, sobretudo com muitos rótulos.
Para não vazar rótulo, as 4 dobras são feitas por GRUPO de quase-duplicatas (razão >= 0,85):
nenhuma quase-duplicata de um item avaliado aparece como exemplo.

  python v3_muitos_exemplos.py gerar [--pdf]            -> calibracao/v3_MS_f{1..4}/lotes/lote_NN.txt
  python v3_muitos_exemplos.py salvar --fold 1 --lote 1 --modelo claude --compacto "R001|1||0|DE|Work Environment;..."
  python v3_muitos_exemplos.py pontuar                  -> acurácia por modelo e voto
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "prompts"))
import prompt_builder as pb  # noqa: E402
from chat_lotes import ids_opacos  # noqa: E402
from rotular_llm import DADOS, carregar_itens  # noqa: E402

CAL = AQUI / "calibracao"
SIG = {"PE": pb.PE, "DE": pb.DE, "PC": pb.PC}
SIGLA = {v: k for k, v in SIG.items()}
MODELOS = ("claude", "chatgpt", "gemini")
K = 4
LOTE = 28


def norm(t):
    return re.sub(r"[^a-z ]", "", t.lower().replace("​", "")).strip()


def tudo() -> pd.DataFrame:
    df = pd.read_csv(DADOS).reset_index().rename(columns={"index": "id", "Risks": "texto"})
    return df[["id", "texto", "classe", "elemento"]]


def dobras():
    """id -> dobra (1..K) só para os 224 avaliáveis; grupos de quase-duplicatas ficam juntos."""
    df = tudo()
    n = len(df)
    tx = [norm(t) for t in df["texto"]]
    pai = list(range(n))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if SequenceMatcher(None, tx[i], tx[j]).ratio() >= 0.85:
                pai[raiz(i)] = raiz(j)
    aval = set(carregar_itens()["id"])
    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(int(df.iloc[i]["id"]))
    gs = sorted(([x for x in g if x in aval] for g in grupos.values()), key=lambda g: (-len(g), g))
    gs = [g for g in gs if g]
    rnd = random.Random(11)
    rnd.shuffle(gs)
    gs.sort(key=len, reverse=True)
    tam = [0] * K
    out = {}
    for g in gs:
        k = tam.index(min(tam))
        for i in g:
            out[i] = k + 1
        tam[k] += len(g)
    return out


def sequencia(df):
    """Ordem global fixa dos exemplos (classes intercaladas, seed 5); cada dobra só filtra."""
    rnd = random.Random(5)
    por = {c: [] for c in (pb.PE, pb.DE, pb.PC)}
    for r in df.itertuples():
        por[r.classe].append(r)
    for c in por:
        rnd.shuffle(por[c])
    seq = []
    while any(por.values()):
        for c in (pb.PE, pb.DE, pb.PC):
            if por[c]:
                seq.append(por[c].pop())
    return seq


def shots(df, excluir_ids):
    return [r for r in sequencia(df) if r.id not in excluir_ids]


def mensagem(df, fold_ids, lote, pdf=False):
    base = pb.mensagem_chat("F2", "O1", [("X", "x")])
    cabeca = base.split("<exemplos>")[0]
    L = [cabeca.rstrip(), "", "<exemplos>",
         "Os exemplos abaixo são enunciados já rotulados por especialistas, na forma "
         '"enunciado" => classe | elemento. Todos são incluir = true, sem múltiplos riscos. '
         "Sua resposta, porém, deve seguir o formato JSON definido em <formato>."]
    for r in shots(df, fold_ids):
        L.append(f'"{" ".join(r.texto.split())}" => {r.classe} | {r.elemento}')
    L += ["</exemplos>", "", "<enunciados>"]
    L += [f'<enunciado id="{i}">{" ".join(t.split())}</enunciado>' for i, t in lote]
    L.append("</enunciados>")
    txt = "\n".join(L) + "\n"
    if pdf:
        txt = ("Anexo: relatório original da taxonomia (Carr et al., 1993, CMU/SEI-93-TR-6). "
               "Use-o como referência das definições; a tarefa e o formato de saída são os descritos abaixo.\n\n") + txt
    return txt


def gerar(pdf=False):
    df = tudo()
    d = dobras()
    op = ids_opacos().set_index("id")["rid"]
    print("itens por dobra:", Counter(d.values()))
    for k in range(1, K + 1):
        ids = sorted(i for i, f in d.items() if f == k)
        cl = Counter(df.set_index("id").loc[ids, "classe"])
        pasta = CAL / f"v3_MS{'_pdf' if pdf else ''}_f{k}"
        (pasta / "lotes").mkdir(parents=True, exist_ok=True)
        (pasta / "respostas").mkdir(exist_ok=True)
        itens = sorted(((op[i], df.set_index("id").loc[i, "texto"]) for i in ids))
        pd.Series({op[i]: k for i in ids}).to_csv(pasta / "itens_da_dobra.csv", header=["dobra"])
        for n, ini in enumerate(range(0, len(itens), LOTE), 1):
            lote = itens[ini:ini + LOTE]
            (pasta / "lotes" / f"lote_{n:02d}.txt").write_text(mensagem(df, set(ids), lote, pdf), encoding="utf-8")
        print(f"{pasta.name}: {len(itens)} itens, {len(range(0, len(itens), LOTE))} lotes, classes {dict(cl)}")
    ex = (CAL / f"v3_MS{'_pdf' if pdf else ''}_f1" / "lotes" / "lote_01.txt").read_text()
    print("caracteres do lote 1 da dobra 1:", len(ex), "| ~tokens:", len(ex) // 3)


def salvar(fold, lote, modelo, compacto, pdf=False):
    linhas = []
    for reg in compacto.strip().strip(";").split(";"):
        rid, inc, mot, multi, cl, el = reg.split("|")
        linhas.append(json.dumps({"id": rid, "incluir": inc == "1", "motivo_exclusao": mot or None,
                                  "multiplos_riscos": multi == "1", "classe": SIG.get(cl, cl),
                                  "elemento": el}, ensure_ascii=False))
    pasta = CAL / f"v3_MS{'_pdf' if pdf else ''}_f{fold}"
    esp = set(re.findall(r'<enunciado id="(R\d+)"', (pasta / "lotes" / f"lote_{lote:02d}.txt").read_text()))
    obt = {json.loads(l)["id"] for l in linhas}
    if esp != obt:
        sys.exit(f"IDs divergem: faltam {sorted(esp - obt)} sobram {sorted(obt - esp)}")
    arq = pasta / "respostas" / f"{modelo}_lote_{lote:02d}.txt"
    arq.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"{arq.name}: {len(linhas)} linhas")


def pontuar(pdf=False):
    df = tudo().set_index("id")
    op = ids_opacos().set_index("rid")["id"]
    pred = {m: {} for m in MODELOS}
    for k in range(1, K + 1):
        pasta = CAL / f"v3_MS{'_pdf' if pdf else ''}_f{k}" / "respostas"
        for arq in sorted(pasta.glob("*_lote_*.txt")):
            m = arq.name.split("_")[0]
            for l in arq.read_text().splitlines():
                if l.strip():
                    o = json.loads(l)
                    pred[m][o["id"]] = (o["classe"], o["elemento"], o["incluir"])
    ids = sorted(set().union(*[set(p) for p in pred.values()]))
    print("modelo   n   acc_classe  acc_elem  inc=false")
    voto = []
    for m in MODELOS:
        p = pred[m]
        n = len(p)
        if not n:
            continue
        ac = sum(df.loc[op[r], "classe"] == c for r, (c, e, i) in p.items()) / n
        ae = sum(df.loc[op[r], "elemento"] == e for r, (c, e, i) in p.items()) / n
        nf = sum(not i for c, e, i in p.values())
        print(f"{m:8s} {n:3d}  {ac:.3f}       {ae:.3f}     {nf}")
    comuns = [r for r in ids if all(r in pred[m] for m in MODELOS)]
    if comuns:
        ok = 0
        for r in comuns:
            c = Counter(pred[m][r][0] for m in MODELOS).most_common(1)
            ok += c[0][1] >= 2 and c[0][0] == df.loc[op[r], "classe"]
        print(f"voto     {len(comuns):3d}  {ok / len(comuns):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("acao", choices=["gerar", "salvar", "pontuar"])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--lote", type=int)
    ap.add_argument("--modelo")
    ap.add_argument("--compacto")
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    if a.acao == "gerar":
        gerar(a.pdf)
    elif a.acao == "salvar":
        salvar(a.fold, a.lote, a.modelo, a.compacto, a.pdf)
    else:
        pontuar(a.pdf)
