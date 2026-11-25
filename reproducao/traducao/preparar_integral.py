"""T3: prepara a retradução dos itens LLIS com texto integral (pelos 3 chats + MBR, mesmo procedimento).

Rodar DEPOIS de ../comparar_llis_integral.py. Entrada: ../rotulagem_llis_integral/
comparacao_truncado_integral.csv e mapa_ids.csv (texto integral com teto de 1.500 palavras).

O que faz:
1. Guarda a versão truncada: itens_v1_truncado.csv, traducao_final_v1_truncado.csv,
   qualidade_por_fonte_v1_truncado.csv (só na primeira execução; nunca sobrescreve).
2. Reescreve itens.csv a partir da v1: para os LLIS comparados, `en` passa a ser o texto integral e
   `aceito` passa a ser o voto integral. Entram os novos incluídos; saem os que não são aceitos nem
   teste (lista em saem_do_corpus.csv). Garcia, PERIL e McConnell não mudam.
3. Gera lotes_integral/lote_INN.txt (cabeçalho e glossário dos demais lotes), por orçamento de
   caracteres do texto EN, e lotes_integral/ordem.csv. Respostas: resultados/{modelo}_integral/lote_INN.json

  python preparar_integral.py
"""
import csv
import shutil
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
INTEG = AQUI.parent / "rotulagem_llis_integral"
PASTA = AQUI / "lotes_integral"
ORC_EN = 6000   # caracteres de texto EN por lote: o relote llis5 (~3 mil) passou; lotes de ~15 mil truncaram a resposta.
                # Se ChatGPT/Gemini truncarem logo nos primeiros lotes, baixar para 4000 e rodar de novo ANTES de enviar o resto (simulação: 95 itens -> 46 lotes; com 6000, 26)
MAX_ITENS = 5   # mesmo tamanho do relote llis5, que ChatGPT e Gemini devolveram sem truncar
V1 = ["itens.csv", "traducao_final.csv", "qualidade_por_fonte.csv"]


def guardar_v1():
    for nome in V1:
        dest = AQUI / nome.replace(".csv", "_v1_truncado.csv")
        if not dest.exists():
            shutil.copy2(AQUI / nome, dest)
            print("guardado:", dest.name)


def main():
    guardar_v1()
    comp = pd.read_csv(INTEG / "comparacao_truncado_integral.csv")
    mapa = pd.read_csv(INTEG / "mapa_ids.csv").set_index("rid")
    v1 = pd.read_csv(AQUI / "itens_v1_truncado.csv")

    novo = {r["rid"]: r for r in comp.to_dict("records")}
    linhas, saem = [], []
    for r in v1.to_dict("records"):
        c = novo.get(r["rid"])
        if c is None:
            linhas.append(r)
            continue
        if c["retraduzir"]:
            linhas.append({**r, "aceito": bool(c["voto_incluir_int"]), "en": mapa.loc[r["rid"], "texto"]})
        else:
            saem.append({"rid": r["rid"], "aceito_v1": r["aceito"], "teste": r["teste"],
                         "voto_incluir_int": c["voto_incluir_int"],
                         "motivo": "voto integral exclui (C1–C3) e não é do teste neutro"})
    ja = set(v1["rid"])
    entram = [c for c in novo.values() if c["retraduzir"] and c["rid"] not in ja]
    for c in sorted(entram, key=lambda x: x["rid"]):
        linhas.append({"rid": c["rid"], "fonte": "llis", "grupo": str(c["categoria_origem"]),
                       "aceito": bool(c["voto_incluir_int"]), "teste": bool(c["teste"]),
                       "en": mapa.loc[c["rid"], "texto"]})
    pd.DataFrame(linhas, columns=v1.columns).to_csv(AQUI / "itens.csv", index=False)
    pd.DataFrame(saem, columns=["rid", "aceito_v1", "teste", "voto_incluir_int", "motivo"]).to_csv(
        AQUI / "saem_do_corpus.csv", index=False)

    alvo = sorted([r for r in linhas if r["rid"] in novo], key=lambda x: x["rid"])
    cabecalho = (AQUI / "lotes" / "lote_20.txt").read_text().split("GLOSSÁRIO FIXO")[0]
    glossario = (AQUI / "glossario.md").read_text()
    PASTA.mkdir(exist_ok=True)
    for velho in PASTA.glob("lote_I*.txt"):
        velho.unlink()
    lotes, atual, tam = [], [], 0
    for r in alvo:
        n = len(r["en"])
        if atual and (len(atual) >= MAX_ITENS or tam + n > ORC_EN):
            lotes.append(atual)
            atual, tam = [], 0
        atual.append(r)
        tam += n
    if atual:
        lotes.append(atual)
    ordem = []
    for k, bloco in enumerate(lotes, 1):
        nome = f"lote_I{k:02d}.txt"
        corpo = [cabecalho + glossario, "Documento: fonte=llis", "ITENS:"]
        corpo += [f'{{"id": "{i["rid"]}", "en": "{i["en"].replace(chr(34), chr(39))}"}}' for i in bloco]
        (PASTA / nome).write_text("\n".join(corpo) + "\n")
        ordem += [(nome, i["rid"]) for i in bloco]
    with open(PASTA / "ordem.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lote", "rid"])
        w.writerows(ordem)
    print(f"itens.csv: {len(v1)} -> {len(linhas)} (saem {len(saem)}, entram {len(entram)})")
    print(f"a retraduzir: {len(alvo)} em {len(lotes)} lotes (x3 modelos = {3 * len(lotes)} conversas)")


if __name__ == "__main__":
    main()
