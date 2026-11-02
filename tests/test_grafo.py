from tcc_pipeline.config import carregar_config
from tcc_pipeline.esquema import RiscoExtraido
from tcc_pipeline.grafo import ORDEM, Nos, construir_grafo


def _anota(nome, visitados):
    def no(_):
        visitados.append(nome)
        return {}
    return no


def test_nos_rodam_na_ordem_da_especificacao():
    visitados = []
    construir_grafo(Nos(**{n: _anota(n, visitados) for n in ORDEM})).invoke({})
    assert visitados == ["g1", "extrator", "g2", "analista", "g3", "consolidador", "g4"]


def test_documento_recusado_no_g1_nao_chega_ao_extrator():
    visitados = []
    nos = {n: _anota(n, visitados) for n in ORDEM}
    nos["g1"] = lambda _: {"recusado": True}
    saida = construir_grafo(Nos(**nos)).invoke({})
    assert visitados == [] and saida["recusado"] is True


def test_grafo_gera_diagrama_com_os_sete_nos():
    mermaid = construir_grafo().get_graph().draw_mermaid()
    assert all(n in mermaid for n in ORDEM)


def test_risco_extraido_nao_tem_elemento_nesta_versao():
    assert "elemento" not in RiscoExtraido.model_fields


def test_configuracao_padrao_segue_a_especificacao():
    c = carregar_config()
    assert c.extrator.modelo == "qwen3:8b" and c.extrator.usar_ancoras
    assert (c.extrator.janela_palavras, c.extrator.sobreposicao_palavras) == (600, 100)
    assert c.extrator.num_ctx == 4096 and c.extrator.seed == 42 and c.extrator.novas_tentativas == 2
    assert c.guardrails.limiar_trecho == 90 and c.analista.motor == "e5_logreg"
