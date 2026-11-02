"""E10: avalia os motores selados contra o rotulo humano, uma unica vez. So funciona depois da rotulagem.

A comparacao com o voto dos LLMs (T6 de HANDOFF-POS-ROTULAGEM.md) e feita a parte, tambem depois da rotulagem.
"""
import json
import sys

import pandas as pd

from tcc_pipeline.analista.registro import FINAL, SELECAO
from tcc_pipeline.corpus import EXPERIMENTOS, carregar_itens
from tcc_pipeline.listas import _marcado
from tcc_pipeline.teste_neutro import ErroTesteNeutro, avaliar, carregar_gabarito, pastas_seladas, sha256

GABARITO = EXPERIMENTOS / "traducao" / "teste_neutro_rotulado.csv"
CONGELAMENTO = EXPERIMENTOS / "traducao" / "CONGELAMENTO_GABARITO.txt"
RESULTADO = SELECAO / "resultado_teste_neutro.json"


def main() -> int:
    if not GABARITO.exists():
        print(f"O gabarito ainda nao existe ({GABARITO.name}). Nada foi aberto.")
        return 2
    if RESULTADO.exists():
        print("O teste neutro ja foi avaliado: ele so vale uma vez.")
        return 2
    it = carregar_itens()
    try:
        g = carregar_gabarito(GABARITO, set(it.loc[_marcado(it.teste), "rid"]))
        if len(g) < 100 and "--parcial" not in sys.argv:
            print(f"So {len(g)} de 100 itens rotulados. Confirme com --parcial, se for mesmo o resultado final.")
            return 2
        CONGELAMENTO.write_text(f"{sha256(GABARITO)}  {GABARITO.name}\n{len(g)} rotulados, {int(g.incluir.sum())} incluidos\n")
        res = avaliar(g, pastas_seladas(FINAL))
    except ErroTesteNeutro as e:
        print(f"Erro: {e}")
        return 2
    RESULTADO.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(pd.DataFrame(res["motores"]).T.round(3).to_string())
    print(f"\nrotulados {res['rotulados']} | incluidos {res['incluidos']} | gravado em {RESULTADO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
