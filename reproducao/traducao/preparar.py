"""Prepara a tradução PT-BR: sorteia o teste neutro, monta itens e lotes por documento.

Conjunto a traduzir = 489 aceitos (PERIL+McConnell+LLIS) + 100 do teste neutro (sorteio simples
de 2.397, semente 42) + 230 do Garcia. Itens do teste que o filtro aceitou saem do corpus de treino.
Saídas: itens.csv, teste_ids.csv, lotes/lote_NN.txt, lotes/resumo.csv
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
EXP = AQUI.parent
SEMENTE = 42
N_TESTE = 100
MAX_CURTO, MAX_LLIS, MAX_GARCIA = 30, 25, 20

pool = []
for arq in ["rotulagem_corpus/corpus_rotulado.csv", "rotulagem_llis/corpus_rotulado.csv"]:
    df = pd.read_csv(EXP / arq)
    for r in df.itertuples(index=False):
        pool.append(dict(rid=r.rid, fonte=r.fonte, grupo=str(r.categoria_origem),
                         en=str(r.texto), aceito=bool(r.voto_incluir)))
assert len({p["rid"] for p in pool}) == len(pool), "rid duplicado"
assert len(pool) == 2397

rng = random.Random(SEMENTE)
teste_ids = {p["rid"] for p in rng.sample(pool, N_TESTE)}
for p in pool:
    p["teste"] = p["rid"] in teste_ids

aceitos = [p for p in pool if p["aceito"]]
excluir_do_treino = [p for p in aceitos if p["teste"]]

garcia = pd.read_csv(EXP / "datasets-sei/sei_garcia_230.csv")
itens = []
for p in aceitos:
    itens.append(p)  # aceito (teste ou não): mesma pipeline
for p in pool:
    if p["teste"] and not p["aceito"]:
        itens.append(p)
for i, r in enumerate(garcia.itertuples(index=False), 1):
    itens.append(dict(rid=f"GA{i:03d}", fonte="garcia", grupo=str(r.Study), en=str(r.Risks),
                      aceito=True, teste=False))

seen = set()
itens = [i for i in itens if not (i["rid"] in seen or seen.add(i["rid"]))]

with open(AQUI / "itens.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rid", "fonte", "grupo", "aceito", "teste", "en"])
    for i in itens:
        w.writerow([i["rid"], i["fonte"], i["grupo"], i["aceito"], i["teste"], i["en"]])

with open(AQUI / "teste_ids.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rid", "fonte", "aceito_pelo_filtro"])
    for p in sorted([p for p in pool if p["teste"]], key=lambda x: x["rid"]):
        w.writerow([p["rid"], p["fonte"], p["aceito"]])

# lotes: por documento (fonte+grupo); LLIS em blocos consecutivos (não há categoria)
def chave(i):
    if i["fonte"] == "llis":
        return ("llis", "")
    return (i["fonte"], i["grupo"])

grupos: dict = {}
for i in itens:
    grupos.setdefault(chave(i), []).append(i)

lotes = []
for (fonte, grupo), lst in sorted(grupos.items()):
    tam = MAX_LLIS if fonte == "llis" else MAX_GARCIA if fonte == "garcia" else MAX_CURTO
    lst = sorted(lst, key=lambda x: x["rid"])
    for k in range(0, len(lst), tam):
        lotes.append((fonte, grupo, lst[k:k + tam]))

GLOSSARIO = Path(AQUI / "glossario.md").read_text() if (AQUI / "glossario.md").exists() else ""
CABECALHO = (
    "Você é tradutor(a) técnico(a) de Engenharia de Software: EN → PT-BR.\n"
    "Traduza TODOS os itens abaixo, como um único documento, mantendo a coerência entre eles.\n"
    "Regras:\n"
    "- Português do Brasil, registro técnico e neutro.\n"
    "- Use exatamente os termos do glossário para classes e elementos do SEI.\n"
    "- Não resuma, não acrescente, não omita. Preserve números e nomes próprios.\n"
    "- Responda SOMENTE um JSON: lista de objetos {\"id\": \"...\", \"pt\": \"...\"}, na mesma ordem.\n"
)

resumo = []
for n, (fonte, grupo, lst) in enumerate(lotes, 1):
    nome = f"lote_{n:02d}.txt"
    doc = f"Documento: fonte={fonte}" + (f"; categoria={grupo}" if grupo else "")
    corpo = [CABECALHO, GLOSSARIO, doc, "ITENS:"]
    corpo += [f'{{"id": "{i["rid"]}", "en": "{i["en"].replace(chr(34), chr(39))}"}}' for i in lst]
    (AQUI / "lotes" / nome).write_text("\n".join(corpo) + "\n")
    resumo.append([nome, fonte, grupo, len(lst), sum(i["teste"] for i in lst)])

with open(AQUI / "lotes" / "resumo.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lote", "fonte", "grupo", "n_itens", "n_teste"])
    w.writerows(resumo)

print(f"pool={len(pool)} aceitos={len(aceitos)} teste={len(teste_ids)}")
print(f"teste: aceitos pelo filtro={sum(p['aceito'] for p in pool if p['teste'])}, "
      f"rejeitados={sum(not p['aceito'] for p in pool if p['teste'])}")
print(f"teste que sai do treino (aceito e no teste): {len(excluir_do_treino)}")
print(f"itens a traduzir: {len(itens)}  (aceitos {len(aceitos)} + teste rejeitado "
      f"{sum(1 for p in pool if p['teste'] and not p['aceito'])} + garcia {len(garcia)})")
print(f"lotes: {len(lotes)}  (x3 modelos = {3*len(lotes)} conversas)")
