"""Gera dados/perfil_{idioma}.npz para o G3: embeddings do treino e o limite de "fora do perfil".

O limite e o percentil 5 da maior similaridade de cada item do desenvolvimento com os itens das outras dobras.
Os dois idiomas usam o e5, o mesmo encoder do motor. Em portugues, o e5 deixa os textos traduzidos muito parecidos
e a regra quase nao marca nada: isso e registrado como limite, e nao corrigido com outro encoder.
"""
import numpy as np
import pandas as pd

from tcc_pipeline.analista.embeddings import E5, embeddings
from tcc_pipeline.analista.registro import FINAL
from tcc_pipeline.corpus import DADOS

ENCODER = {"pt": E5, "en": E5}


def main():
    t = pd.read_csv(FINAL / "treino.csv")
    for idioma, encoder in ENCODER.items():
        E = embeddings(encoder, t[f"texto_{idioma}"].astype(str).tolist())
        dev = (t.divisao == "dev").to_numpy()
        dobra, Ed = t.dobra.to_numpy()[dev], E[dev]
        S = Ed @ Ed.T
        S[dobra[:, None] == dobra[None, :]] = -1
        limite = float(np.percentile(S.max(1), 5))
        np.savez(DADOS / f"perfil_{idioma}.npz", E=E, limite=limite, encoder=encoder)
        print(f"{idioma}: {encoder}, {len(E)} itens, limite {limite:.3f}")


if __name__ == "__main__":
    main()
