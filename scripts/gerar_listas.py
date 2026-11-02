"""Gera dados/relatorios_limpos.csv e dados/bloqueio.json. Imprime so contagens."""
import json
from datetime import date

import pandas as pd

from tcc_pipeline.corpus import BLOQUEIO, DADOS, LIMPOS, MAPA_LLIS, PILOTO, carregar_itens, carregar_longos
from tcc_pipeline.listas import hashes_bloqueados, separar


def main():
    longos, itens = carregar_longos(), carregar_itens()
    mapa = pd.read_csv(MAPA_LLIS, usecols=["rid", "texto"])
    s = separar(longos, mapa, itens)

    DADOS.mkdir(exist_ok=True)
    limpos = pd.DataFrame({"id": s.limpos})
    limpos.to_csv(LIMPOS, index=False)
    # os 10 do piloto servem para ajustar o prompt; a avaliacao usa o resto, nunca estes
    limpos.sample(10, random_state=42).sort_values("id").to_csv(PILOTO, index=False)
    BLOQUEIO.write_text(json.dumps({
        "gerado_em": date.today().isoformat(),
        "ids_bloqueados": s.bloqueados,
        "hashes": hashes_bloqueados(longos, itens, s.bloqueados),
    }, indent=1))

    print(f"relatorios: {len(longos)}")
    print(f"bloqueados: {len(s.bloqueados)} (por id: {s.por_id}; por texto quase igual: {s.por_texto})")
    print(f"repetidos retirados: {len(s.repetidos)}")
    print(f"limpos: {len(s.limpos)}")


if __name__ == "__main__":
    main()
