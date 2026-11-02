"""Tudo aqui usa arquivos de brinquedo em pasta temporaria. Nenhum teste abre as predicoes seladas de verdade."""
import hashlib
import json

import pandas as pd
import pytest

from tcc_pipeline.analista.base import CLASSES
from tcc_pipeline.teste_neutro import ARQ_PREDICOES, ErroTesteNeutro, avaliar, carregar_gabarito, conferir_selos, pastas_seladas, sha256

PE, DE, PC = CLASSES
RIDS = {"R1", "R2", "R3", "R4"}


def _gabarito(tmp_path, linhas, colunas=("rid", "incluir", "classe")):
    p = tmp_path / "g.csv"
    pd.DataFrame(linhas, columns=list(colunas)).to_csv(p, index=False)
    return p


def test_valida_e_normaliza_o_gabarito(tmp_path):
    g = carregar_gabarito(_gabarito(tmp_path, [("R1", "sim", "PE"), ("R2", "nao", ""), ("R3", "", ""), ("R4", "TRUE", "Program Constraints")]), RIDS)
    assert g.set_index("rid").loc["R1", "classe"] == PE and g.set_index("rid").loc["R4", "classe"] == PC
    assert len(g) == 3 and g.incluir.sum() == 2


@pytest.mark.parametrize("linhas,msg", [([("R9", "sim", "PE")], "fora"), ([("R1", "talvez", "PE")], "incluir"), ([("R1", "sim", "XX")], "classe"), ([("R1", "sim", "PE"), ("R1", "nao", "")], "repetidos")])
def test_gabarito_invalido_e_recusado(tmp_path, linhas, msg):
    with pytest.raises(ErroTesteNeutro, match=msg):
        carregar_gabarito(_gabarito(tmp_path, linhas), RIDS)


def test_coluna_faltando_explica_o_problema(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("rid;incluir;classe\nR1;sim;PE\n")
    with pytest.raises(ErroTesteNeutro, match="Google Planilhas"):
        carregar_gabarito(p, RIDS)


def _selados(tmp_path, preds):
    pastas = {}
    for chave, classes in preds.items():
        d = tmp_path / chave[0] / chave[1]
        d.mkdir(parents=True)
        arq = d / ARQ_PREDICOES
        pd.DataFrame(dict(rid=[r for r, _ in classes], classe=[c for _, c in classes], confianca=.9)).to_csv(arq, index=False)
        (d / "SELO.txt").write_text(f"{hashlib.sha256(arq.read_bytes()).hexdigest()}  {arq.name}\n")
        pastas[chave] = d
    return pastas


G = pd.DataFrame(dict(rid=["R1", "R2", "R3"], incluir=[True, True, False], classe=[PE, DE, None]))
BOM = [("R1", PE), ("R2", DE), ("R3", PC)]
RUIM = [("R1", DE), ("R2", DE), ("R3", PC)]


def _preds():
    return {("pt", "e5_logreg"): BOM, ("pt", "tfidf_svm"): RUIM, ("en", "e5_logreg"): BOM}


def test_avalia_so_os_itens_incluidos_e_nao_expoe_item(tmp_path):
    r = avaliar(G, _selados(tmp_path, _preds()))
    assert r["rotulados"] == 3 and r["incluidos"] == 2
    assert r["motores"]["pt/e5_logreg"]["n"] == 2 and r["motores"]["pt/e5_logreg"]["acc"] == 1 and r["motores"]["pt/tfidf_svm"]["acc"] == .5
    assert "R1" not in json.dumps(r)
    assert r["mcnemar_contra_e5"]["pt/tfidf_svm"]["a_so"] == 1


def test_selo_quebrado_interrompe_antes_de_avaliar(tmp_path):
    p = _selados(tmp_path, _preds())
    with (p[("pt", "tfidf_svm")] / ARQ_PREDICOES).open("a") as f:
        f.write("R4,x,1\n")
    with pytest.raises(ErroTesteNeutro, match="selo quebrado"):
        avaliar(G, p)


def test_item_sem_predicao_interrompe(tmp_path):
    with pytest.raises(ErroTesteNeutro, match="sem predição"):
        avaliar(G, _selados(tmp_path, {("pt", "e5_logreg"): [("R1", PE)], ("en", "e5_logreg"): BOM}))


def test_pastas_cobrem_os_sete_motores_sem_abrir_nada(tmp_path):
    p = pastas_seladas(tmp_path)
    assert len(p) == 7 and p[("pt", "e5_logreg")] == tmp_path and p[("en", "tfidf_svm")] == tmp_path / "en" / "tfidf_svm"


def test_selos_reais_batem_sem_ler_o_conteudo():
    """Compara so o hash dos arquivos reais: o conteudo nao e interpretado nem exibido."""
    from tcc_pipeline.analista.registro import FINAL
    if not (FINAL / "SELO.txt").exists():
        pytest.skip("modelo final ausente")
    conferir_selos(pastas_seladas(FINAL))
