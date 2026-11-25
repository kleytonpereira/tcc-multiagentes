"""Relote da LLIS em blocos de 5 itens para ChatGPT e Gemini (respostas longas não cabem na leitura).

Mesmo cabeçalho e glossário dos lotes principais. Itens = LLIS de itens.csv, em ordem de rid.
Saída: lotes_llis5/lote_L01.txt ... ; ordem.csv (lote, rid).
O Claude mantém os lotes 20-30 de 25 itens (já validados).
"""
import csv, re
from pathlib import Path

AQUI = Path(__file__).resolve().parent
TAM = 5
itens = [r for r in csv.DictReader(open(AQUI / "itens.csv")) if r["fonte"] == "llis"]
itens.sort(key=lambda r: r["rid"])
cabecalho = (AQUI / "lotes" / "lote_20.txt").read_text().split("GLOSSÁRIO FIXO")[0]
glossario = (AQUI / "glossario.md").read_text()
pasta = AQUI / "lotes_llis5"
pasta.mkdir(exist_ok=True)
ordem = []
for n, k in enumerate(range(0, len(itens), TAM), 1):
    bloco = itens[k:k + TAM]
    nome = f"lote_L{n:02d}.txt"
    corpo = [cabecalho + glossario, "Documento: fonte=llis", "ITENS:"]
    corpo += [f'{{"id": "{i["rid"]}", "en": "{i["en"].replace(chr(34), chr(39))}"}}' for i in bloco]
    (pasta / nome).write_text("\n".join(corpo) + "\n")
    ordem += [(nome, i["rid"]) for i in bloco]
with open(pasta / "ordem.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["lote", "rid"]); w.writerows(ordem)
print("itens LLIS:", len(itens), "lotes:", n)
