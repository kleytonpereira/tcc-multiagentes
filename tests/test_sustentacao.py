import pytest

from tcc_pipeline.config import carregar_config
from tcc_pipeline.esquema import Janela, RiscoExtraido
from tcc_pipeline.guardrails.g2 import no_g2
from tcc_pipeline.guardrails.g3 import g3_verificar
from tcc_pipeline.guardrails.sustentacao import fraca
from tcc_pipeline.analista.base import predicoes

import numpy as np

TEXTO = "The flight software requirements kept changing late in the project because the customer revised the mission."
TRECHO = "requirements kept changing late in the project"
J = Janela(documento_id="d", indice=0, inicio=0, fim=3, texto=TEXTO)
R = RiscoExtraido(enunciado="Requisitos podem mudar.", trechos=[TRECHO], janelas=[0])


class Fixo:
    def __init__(self, contradiction):
        self.c, self.pares = contradiction, []

    def pontuar(self, pares):
        self.pares += pares
        return [dict(entailment=.1, neutral=.9 - self.c, contradiction=self.c) for _ in pares]


def _g2(verificador):
    return no_g2(90, set(), verificador)({"riscos_brutos": [R], "janelas": [J], "eventos": []})


def test_limiar_de_contradicao():
    assert fraca(dict(contradiction=.5)) and not fraca(dict(contradiction=.49)) and not fraca({})


def test_contradicao_marca_e_nao_descarta():
    s = _g2(Fixo(.8))
    r = s["riscos_extraidos"][0]
    assert r.sustentacao_fraca and r.sustentacao["contradiction"] == .8
    assert [e.regra for e in s["eventos"]] == ["sustentacao_fraca"]


def test_passa_o_trecho_como_premissa():
    v = Fixo(.1)
    assert not _g2(v)["riscos_extraidos"][0].sustentacao_fraca
    assert v.pares == [(TRECHO, "Requisitos podem mudar.")]


def test_desligada_por_padrao_nao_pontua_nem_marca():
    s = _g2(None)
    assert s["riscos_extraidos"][0].sustentacao is None and s["eventos"] == []
    assert carregar_config().guardrails.verificar_sustentacao is False


def test_g3_leva_a_marca_para_a_revisao():
    r = R.model_copy(update={"sustentacao_fraca": True})
    saida, _ = g3_verificar([r], predicoes(np.array([[.9, .05, .05]]), "m", "v"), .7, [False])
    assert saida[0].revisao and saida[0].motivos_revisao == ["sustentacao_fraca"]


@pytest.mark.parametrize("com", [True])
def test_lista_sem_risco_nao_chama_o_modelo(com):
    v = Fixo(.1)
    no_g2(90, set(), v)({"riscos_brutos": [], "janelas": [], "eventos": []})
    assert v.pares == []
