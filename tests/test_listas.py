import json

import pandas as pd
import pytest

from tcc_pipeline import corpus
from tcc_pipeline.corpus import hash_texto, normalizar, texto_relatorio
from tcc_pipeline.listas import separar

LONGA = " ".join(f"palavra{i}" for i in range(60))


def _longos(*linhas):
    return pd.DataFrame(linhas, columns=["id", "titulo", "licao", "evento", "recomendacao"])


def _itens(*linhas):
    return pd.DataFrame(linhas, columns=["rid", "fonte", "teste", "en"])


def _mapa(*linhas):
    return pd.DataFrame(linhas, columns=["rid", "texto"])


def test_normalizar_ignora_caixa_e_pontuacao():
    assert normalizar("Risco:  ALTO, (agora)!") == "risco alto agora"
    assert hash_texto("Risco ALTO!") == hash_texto("risco alto")


def test_texto_relatorio_pula_campos_vazios():
    linha = pd.Series({"titulo": "T", "licao": float("nan"), "evento": " ", "recomendacao": "R"})
    assert texto_relatorio(linha) == "T\n\nR"


def test_relatorio_no_corpus_por_id_fica_bloqueado():
    longos = _longos((1, "Titulo um", "licao um " + LONGA, None, None), (2, "Titulo dois", "licao dois", None, None))
    mapa = _mapa(("R1", "Titulo um licao um " + LONGA), ("R2", "Titulo dois licao dois"))
    s = separar(longos, mapa, _itens(("R1", "llis", 0, "curto")))
    assert s.bloqueados == [1] and s.limpos == [2] and s.por_id == 1


def test_relatorio_quase_igual_a_item_fica_bloqueado_por_texto():
    longos = _longos((1, "Outro titulo", "introducao diferente " + LONGA + " final", None, None))
    s = separar(longos, _mapa(("R9", "sem relacao")), _itens(("R5", "llis", 0, LONGA)))
    assert s.bloqueados == [1] and s.por_texto == 1 and s.limpos == []


def test_item_curto_nao_bloqueia_por_acaso():
    longos = _longos((1, "Titulo", "software risk appears here " + LONGA, None, None))
    s = separar(longos, _mapa(("R9", "sem relacao")), _itens(("R5", "llis", 0, "software risk")))
    assert s.limpos == [1]


def test_relatorio_repetido_fica_uma_vez_so():
    longos = _longos((1, "Mesmo", "texto", None, None), (2, "mesmo!", "TEXTO", None, None))
    s = separar(longos, _mapa(("R9", "sem relacao")), _itens(("R5", "llis", 0, "x")))
    assert s.limpos == [1] and s.repetidos == [2]


@pytest.mark.skipif(not corpus.LIMPOS.exists(), reason="rode scripts/gerar_listas.py")
def test_listas_reais_sao_coerentes():
    limpos = set(pd.read_csv(corpus.LIMPOS).id)
    b = json.loads(corpus.BLOQUEIO.read_text())
    assert not limpos & set(b["ids_bloqueados"])
    assert set(b) == {"gerado_em", "ids_bloqueados", "hashes"}
    assert all(len(h) == 64 for h in b["hashes"])
    longos = corpus.carregar_longos()
    assert limpos | set(b["ids_bloqueados"]) <= set(longos.id)
    assert len(limpos) + len(b["ids_bloqueados"]) <= len(longos)
    piloto = set(pd.read_csv(corpus.PILOTO).id)
    assert len(piloto) == 10 and piloto <= limpos
