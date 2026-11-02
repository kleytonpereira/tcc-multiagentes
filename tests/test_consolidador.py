"""Riscos e falhas aqui sao provocados: so teste de software, nunca treino nem metrica."""
import numpy as np
import pytest

from tcc_pipeline.analista.base import CLASSES, RiscoAnalisado
from tcc_pipeline.config import carregar_config
from tcc_pipeline.consolidador import consolidar, no_consolidador
from tcc_pipeline.esquema import EventoGuardrail, RiscoExtraido
from tcc_pipeline.guardrails.g3 import ErroGuardrail
from tcc_pipeline.guardrails.g4 import g4_verificar

PE, DE, PC = CLASSES
A = "Because of unstable requirements the schedule may slip during integration"
A2 = "Because of unstable requirements, the schedule may slip during the integration"
B = "Because of a poorly defined process the team may rework the verification tests"
C = "Because of a budget cut by the customer the contract may be renegotiated later"


def _r(texto, classe=PE, conf=.9, janela=0, trecho=None, motivos=()):
    return RiscoAnalisado(enunciado=texto, trechos=[trecho or f"trecho de {texto[:30]}"], janelas=[janela], ancora_id="A01", classe=classe,
                          probabilidades={c: (conf if c == classe else (1 - conf) / 2) for c in CLASSES}, confianca=conf, motor="m", versao="v",
                          revisao=bool(motivos), motivos_revisao=list(motivos))


def _sem_sentido(textos):
    return np.eye(len(textos))


def _con(riscos, embutir=_sem_sentido):
    return consolidar(riscos, .85, .95, embutir)


def test_textos_quase_iguais_viram_um_so_e_guardam_a_origem():
    f, ev = _con([_r(A, janela=0, trecho="t1"), _r(A2, janela=1, trecho="t2")])
    assert len(f) == 1 and f[0].fundidos == 2 and f[0].trechos == ["t1", "t2"] and f[0].janelas == [0, 1]
    assert f[0].enunciado == A and ev[0].regra == "riscos_fundidos" and ev[0].contagem == 1


def test_textos_diferentes_nao_se_juntam():
    assert len(_con([_r(A), _r(B)])[0]) == 2


def test_confianca_do_fundido_e_a_menor():
    assert _con([_r(A, conf=.9), _r(A2, conf=.6)])[0][0].confianca == .6


def test_conflito_de_classe_vai_para_revisao_com_a_classe_do_mais_confiante():
    f, ev = _con([_r(A, classe=PE, conf=.6), _r(A2, classe=DE, conf=.9)])
    assert f[0].classe == DE and f[0].revisao and "conflito_de_classe" in f[0].motivos_revisao
    assert "conflito_de_classe" in [e.regra for e in ev]


def test_motivo_de_revisao_de_um_membro_passa_para_o_fundido():
    assert _con([_r(A, motivos=["confianca_baixa"]), _r(A2)])[0][0].motivos_revisao == ["confianca_baixa"]


def test_sentido_parecido_marca_sem_juntar():
    f, ev = _con([_r(A), _r(B)], embutir=lambda t: np.ones((len(t), 2)) / np.sqrt(2))
    assert len(f) == 2 and all(r.revisao and "possivel_duplicata" in r.motivos_revisao for r in f)
    assert f[0].possiveis_duplicatas == ["R002"] and f[1].possiveis_duplicatas == ["R001"]
    assert "possivel_duplicata" in [e.regra for e in ev]


def test_sentido_compara_os_trechos_e_nao_os_enunciados():
    vistos = []

    def registra(textos):
        vistos.extend(textos)
        return np.eye(len(textos))
    _con([_r(A, trecho="evidencia um"), _r(B, trecho="evidencia dois")], embutir=registra)
    assert vistos == ["evidencia um", "evidencia dois"]


def test_organiza_por_classe_e_depois_por_janela():
    f, _ = _con([_r(C, classe=PC), _r(B, classe=DE, janela=2), _r(A, classe=PE)])
    assert [r.classe for r in f] == [PE, DE, PC] and [r.id for r in f] == ["R001", "R002", "R003"]


def test_vazio_nao_quebra_e_um_so_nao_calcula_embeddings():
    def proibido(_):
        raise AssertionError("nao deveria calcular")
    assert _con([], proibido) == ([], [])
    assert len(_con([_r(A)], proibido)[0]) == 1


# ---------------------------------------------------------------- G4
def _estado(brutos, analisados, finais, eventos=()):
    x = RiscoExtraido(enunciado="x", trechos=["t"], janelas=[0])
    return {"riscos_brutos": [x] * brutos, "riscos_analisados": analisados, "riscos_finais": finais, "eventos": list(eventos)}


def test_conta_fechada_inclui_descartados_e_fundidos():
    an = [_r(A), _r(A2), _r(C, classe=PC)]
    f, _ = _con(an)
    ev = EventoGuardrail(ponto="G2", regra="trecho_nao_encontrado", acao="descartou")
    assert g4_verificar(_estado(4, an, f, [ev])) == dict(extraidos=4, descartados=1, fundidos=1, finais=2, em_revisao=0)


def test_janela_fora_de_escopo_nao_entra_na_conta_de_descartados():
    ev = EventoGuardrail(ponto="G2", regra="janela_fora_de_escopo", acao="descartou", contagem=5)
    assert g4_verificar(_estado(0, [], [], [ev]))["descartados"] == 0


def test_risco_que_sumiu_interrompe():
    an = [_r(A), _r(C)]
    f, _ = _con(an)
    with pytest.raises(ErroGuardrail, match="nao fecha"):
        g4_verificar(_estado(2, an, f[:1]))


def test_trecho_que_sumiu_interrompe():
    an = [_r(A)]
    f, _ = _con(an)
    f[0].trechos = ["outro"]
    with pytest.raises(ErroGuardrail, match="trechos"):
        g4_verificar(_estado(1, an, f))


def test_marca_de_revisao_incoerente_interrompe():
    an = [_r(A)]
    f, _ = _con(an)
    f[0].revisao = True
    with pytest.raises(ErroGuardrail, match="incoerente"):
        g4_verificar(_estado(1, an, f))


def test_id_repetido_interrompe():
    an = [_r(A), _r(C)]
    f, _ = _con(an)
    f[1].id = f[0].id
    with pytest.raises(ErroGuardrail, match="repetidos"):
        g4_verificar(_estado(2, an, f))


def test_limiares_da_configuracao():
    c = carregar_config().consolidador
    assert c.limiar_texto == .85 and c.limiar_sentido == .90


def test_no_acumula_eventos_no_estado():
    saida = no_consolidador(.85, .95, _sem_sentido)({"riscos_analisados": [_r(A), _r(A2)], "eventos": []})
    assert len(saida["riscos_finais"]) == 1 and saida["eventos"][0].regra == "riscos_fundidos"
