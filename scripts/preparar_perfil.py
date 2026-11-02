"""Gera dados/perfil_{idioma}.npz para o G3: embeddings e5 do treino e o limite de "fora do perfil".

O limite e o percentil 5 da maior similaridade de cada item do desenvolvimento com os itens das outras dobras.
"""
import numpy as np
import pandas as pd

from tcc_pipeline.analista.embeddings import E5, embeddings
from tcc_pipeline.analista.registro import FINAL
from tcc_pipeline.corpus import DADOS


def main():
    t = pd.read_csv(FINAL / "treino.csv")
    for idioma in ("pt", "en"):
        E = embeddings(E5, t[f"texto_{idioma}"].astype(str).tolist())
        dev = (t.divisao == "dev").to_numpy()
        dobra, Ed = t.dobra.to_numpy()[dev], E[dev]
        S = Ed @ Ed.T
        S[dobra[:, None] == dobra[None, :]] = -1
        limite = float(np.percentile(S.max(1), 5))
        np.savez(DADOS / f"perfil_{idioma}.npz", E=E, limite=limite)
        print(f"{idioma}: {len(E)} itens, limite {limite:.3f}")


if __name__ == "__main__":
    main()
