"""T3: compara a rotulagem da LLIS truncada em 90 palavras com a do texto integral (mesmo prompt v3,
mesmos 3 modelos, voto majoritário). Só os itens com n_pal_original > 90 (mesmo rid nas duas etapas).

  python comparar_llis_integral.py
  -> rotulagem_llis_integral/comparacao_truncado_integral.csv  (um item por linha)
  -> rotulagem_llis_integral/comparacao.md                     (contagens)
  -> rotulagem_llis_integral/retraduzir.csv                    (itens a retraduzir pelos 3 modelos + MBR)

Retraduzir = itens que o voto integral inclui OU que estão no teste neutro (o teste é um sorteio fixo
e fica com o texto integral, incluído ou não). Aceitos antes que o voto integral exclui saem do corpus
de treino e não são retraduzidos (lista em traducao/preparar_integral.py -> saem_do_corpus.csv).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
TRUNC = AQUI / "rotulagem_llis" / "corpus_rotulado.csv"
INTEG = AQUI / "rotulagem_llis_integral"
MODELOS = ("claude", "chatgpt", "gemini")
COLS = ["voto_incluir", "voto_classe", "voto_elemento", "acordo_classe", "acordo_incluir", "revisar"]


def multi(df):
    """Quantos modelos marcaram multiplos_riscos (não está no corpus_rotulado: vem das respostas)."""
    import json
    cont = {}
    for arq in (df / "respostas").glob("*_lote_*.txt"):
        for l in arq.read_text().splitlines():
            if l.strip():
                o = json.loads(l)
                cont[o["id"]] = cont.get(o["id"], 0) + bool(o.get("multiplos_riscos"))
    return cont


def main():
    integ = pd.read_csv(INTEG / "corpus_rotulado.csv")
    if integ["acordo_classe"].isna().any():
        sys.exit(f"Rotulagem integral incompleta: {int(integ['acordo_classe'].isna().sum())} itens sem os 3 rótulos")
    mapa = pd.read_csv(INTEG / "mapa_ids.csv")[["rid", "n_pal_original", "n_pal_enviado", "cortado_teto"]]
    trunc = pd.read_csv(TRUNC)
    trunc = trunc[trunc["rid"].isin(integ["rid"])]
    keep = COLS + [f"{m}_{c}" for m in MODELOS for c in ("incluir", "motivo", "classe")]
    df = (trunc[["rid"] + keep].rename(columns={c: c + "_trunc" for c in keep})
          .merge(integ[["rid", "categoria_origem"] + keep].rename(columns={c: c + "_int" for c in keep}), on="rid")
          .merge(mapa, on="rid"))
    mt, mi = multi(AQUI / "rotulagem_llis"), multi(INTEG)
    df["n_multi_trunc"] = df["rid"].map(mt).fillna(0).astype(int)
    df["n_multi_int"] = df["rid"].map(mi).fillna(0).astype(int)
    df["mudou_inclusao"] = df["voto_incluir_trunc"] != df["voto_incluir_int"]
    ambos = df["voto_incluir_trunc"] & df["voto_incluir_int"]
    df["mudou_classe"] = ambos & (df["voto_classe_trunc"] != df["voto_classe_int"])

    itens = pd.read_csv(AQUI / "traducao" / "itens.csv")
    itens = itens[itens["fonte"] == "llis"].set_index("rid")
    df["em_traducao"] = df["rid"].isin(itens.index)
    df["teste"] = df["rid"].map(itens["teste"]).fillna(False).astype(bool)
    df["aceito_antes"] = df["rid"].map(itens["aceito"]).fillna(False).astype(bool)
    df["retraduzir"] = df["voto_incluir_int"].astype(bool) | df["teste"]
    df.to_csv(INTEG / "comparacao_truncado_integral.csv", index=False)
    df.loc[df["retraduzir"], ["rid", "categoria_origem", "voto_incluir_int", "em_traducao", "teste",
                              "aceito_antes", "cortado_teto"]].to_csv(INTEG / "retraduzir.csv", index=False)

    n = len(df)
    tab = pd.crosstab(df["voto_incluir_trunc"], df["voto_incluir_int"],
                      rownames=["truncado"], colnames=["integral"])
    L = ["# LLIS: truncado (90 palavras) × texto integral", "",
         f"Itens comparados: {n} (n_pal_original > 90). Cortados pelo teto de "
         f"{int(pd.read_csv(INTEG / 'mapa_ids.csv')['teto_pal'].iloc[0])} palavras: {int(df['cortado_teto'].sum())}.", "",
         "## Inclusão pelo voto (C1–C3)", "", tab.to_string(), "",
         f"Mudaram de inclusão: {int(df['mudou_inclusao'].sum())} ({df['mudou_inclusao'].mean():.1%}).", "",
         "## Classe pelo voto (só itens incluídos nas duas versões)", "",
         f"Incluídos nas duas: {int(ambos.sum())}; mudaram de classe: {int(df['mudou_classe'].sum())}.", "",
         pd.crosstab(df.loc[ambos, "voto_classe_trunc"], df.loc[ambos, "voto_classe_int"],
                     rownames=["truncado"], colnames=["integral"], dropna=False).to_string() if ambos.any() else "(nenhum)", "",
         "## Acordo entre os 3 modelos", "",
         f"Classe 3/3: truncado {(df['acordo_classe_trunc'] == '3/3').mean():.1%}; integral {(df['acordo_classe_int'] == '3/3').mean():.1%}.",
         f"Inclusão 3/3: truncado {(df['acordo_incluir_trunc'] == '3/3').mean():.1%}; integral {(df['acordo_incluir_int'] == '3/3').mean():.1%}.", "",
         "## Por modelo: mudança de inclusão", ""]
    for m in MODELOS:
        mud = (df[f"{m}_incluir_trunc"] != df[f"{m}_incluir_int"])
        L.append(f"- {m}: {int(mud.sum())} mudaram; incluídos truncado {int(df[f'{m}_incluir_trunc'].sum())} → integral {int(df[f'{m}_incluir_int'].sum())}")
    L += ["", "## Vários riscos (C3), nº de modelos que marcaram multiplos_riscos", "",
          f"≥2 modelos: truncado {int((df['n_multi_trunc'] >= 2).sum())}; integral {int((df['n_multi_int'] >= 2).sum())}.", "",
          "## Motivo de exclusão do voto integral (itens que saíram)", ""]
    sai = df[df["voto_incluir_trunc"] & ~df["voto_incluir_int"]]
    for m in MODELOS:
        L.append(f"- {m}: " + (sai[f"{m}_motivo_int"].value_counts().to_dict().__repr__() if len(sai) else "—"))
    L += ["", "## Efeito sobre a tradução e o teste neutro", "",
          f"A retraduzir: {int(df['retraduzir'].sum())} (incluídos no integral: {int(df['voto_incluir_int'].sum())}; "
          f"do teste neutro: {int(df['teste'].sum())}; já em traducao/itens.csv: {int((df['retraduzir'] & df['em_traducao']).sum())}).",
          f"Aceitos antes que saem pelo voto integral: {int((df['aceito_antes'] & ~df['voto_incluir_int']).sum())}.",
          f"Novos incluídos (não estavam na tradução): {int((df['voto_incluir_int'] & ~df['em_traducao']).sum())}.", ""]
    (INTEG / "comparacao.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
