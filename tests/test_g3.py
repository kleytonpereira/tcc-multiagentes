"""Falhas provocadas no G3: motor com saida errada e itens que precisam de revisao."""
import numpy as np
import pytest

from tcc_pipeline.analista.base import CLASSES, Predicao, predicoes
from tcc_pipeline.esquema import RiscoExtraido
from tcc_pipeline.guardrails.g3 import ErroGuardrail, Perfil, g3_verificar, no_analista, no_g3

R = RiscoExtraido(enunciado="um risco", trechos=["um trecho qualquer aqui"], janelas=[0], ancora_id="A01")


def _p(conf=.8):
    resto = (1 - conf) / 2
    return predicoes(np.array([[conf, resto, resto]]), "m", "v")[0]


def test_confianca_acima_do_limiar_nao_marca():
    saida, ev = g3_verificar([R], [_p(.8)], .7, [False])
    assert not saida[0].revisao and ev == [] and saida[0].classe == CLASSES[0] and saida[0].ancora_id == "A01" and saida[0].elemento is None


def test_confianca_abaixo_do_limiar_marca_revisao():
    saida, ev = g3_verificar([R], [_p(.6)], .7, [False])
    assert saida[0].revisao and saida[0].motivos_revisao == ["confianca_baixa"] and ev[0].ponto == "G3"


def test_motor_sem_limiar_manda_tudo_para_revisao():
    saida, _ = g3_verificar([R], [_p(.99)], None, [False])
    assert saida[0].motivos_revisao == ["motor_sem_limiar"]


def test_fora_do_perfil_marca_mesmo_com_confianca_alta():
    saida, _ = g3_verificar([R], [_p(.99)], .7, [True])
    assert saida[0].motivos_revisao == ["fora_do_perfil"]


@pytest.mark.parametrize("ruim", [
    Predicao(classe="Inventada", probabilidades=dict.fromkeys(CLASSES, 1 / 3), confianca=.33, motor="m", versao="v"),
    Predicao(classe=CLASSES[0], probabilidades=dict.fromkeys(CLASSES, .5), confianca=.5, motor="m", versao="v"),
    Predicao(classe=CLASSES[0], probabilidades={CLASSES[0]: 1.0}, confianca=1.0, motor="m", versao="v"),
])
def test_saida_invalida_do_motor_interrompe(ruim):
    with pytest.raises(ErroGuardrail):
        g3_verificar([R], [ruim], .7, [False])


def test_numero_de_predicoes_diferente_interrompe():
    with pytest.raises(ErroGuardrail):
        g3_verificar([R, R], [_p()], .7, [False, False])


class Fixo:
    nome, versao, limiar = "fixo", "1", .7

    def classificar(self, textos):
        return [_p(.8) for _ in textos]


def test_trocar_de_motor_nao_exige_mudar_os_nos():
    estado = {"riscos_extraidos": [R], "eventos": []}
    estado |= no_analista(Fixo())(estado)
    estado |= no_g3(estado)
    assert estado["riscos_analisados"][0].motor == "m" and not estado["riscos_analisados"][0].revisao


def test_documento_sem_risco_passa_vazio():
    estado = {"riscos_extraidos": [], "eventos": []}
    estado |= no_analista(Fixo())(estado)
    estado |= no_g3(estado)
    assert estado["riscos_analisados"] == []


def test_perfil_marca_o_que_esta_longe_do_treino(monkeypatch):
    monkeypatch.setattr("tcc_pipeline.guardrails.g3.embeddings", lambda enc, t: np.array([[1., 0.], [0., 1.]]))
    assert Perfil(np.array([[1., 0.]]), .5).fora(["perto", "longe"]) == [False, True]


def test_perfil_usa_o_encoder_do_idioma(monkeypatch, tmp_path):
    vistos = []

    def falso(enc, t):
        vistos.append(enc)
        return np.array([[1., 0.]])
    monkeypatch.setattr("tcc_pipeline.guardrails.g3.embeddings", falso)
    arq = tmp_path / "p.npz"
    np.savez(arq, E=np.array([[1., 0.]]), limite=.5, encoder="modelo-pt")
    Perfil.carregar(arq).fora(["x"])
    assert vistos == ["modelo-pt"]
