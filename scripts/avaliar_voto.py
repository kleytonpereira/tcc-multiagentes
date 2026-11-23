"""T6: avalia o voto dos 3 LLMs e cada modelo contra o rotulo humano. So roda depois da rotulagem, e so grava agregados.

Sem o gabarito, sai antes de abrir qualquer arquivo de voto. A analise segue HANDOFF-POS-ROTULAGEM.md §3.1.
"""
import json
import sys

import pandas as pd

from tcc_pipeline.corpus import EXPERIMENTOS, carregar_itens
from tcc_pipeline.listas import _marcado
from tcc_pipeline.teste_neutro import ErroTesteNeutro, avaliar_voto, carregar_gabarito

GABARITO = EXPERIMENTOS / "traducao" / "teste_neutro_rotulado.csv"
VOTOS = [EXPERIMENTOS / "rotulagem_corpus" / "corpus_rotulado.csv", EXPERIMENTOS / "rotulagem_llis" / "corpus_rotulado.csv", EXPERIMENTOS / "rotulagem_llis_integral" / "corpus_rotulado.csv"]
RESULTADO = EXPERIMENTOS / "selecao" / "resultado_voto_teste_neutro.json"


def main() -> int:
    if not GABARITO.exists():
        print("O gabarito ainda nao existe. Nenhum arquivo de voto foi aberto.")
        return 2
    it = carregar_itens()
    try:
        g = carregar_gabarito(GABARITO, set(it.loc[_marcado(it.teste), "rid"]))
    except ErroTesteNeutro as e:
        print(f"Erro: {e}")
        return 2
    # o integral vem por ultimo e substitui o truncado no mesmo rid
    votos = pd.concat([pd.read_csv(p) for p in VOTOS]).drop_duplicates("rid", keep="last")
    r = avaliar_voto(g, votos)
    RESULTADO.write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
