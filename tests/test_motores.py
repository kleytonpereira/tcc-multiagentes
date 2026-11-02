import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

import joblib

from tcc_pipeline.analista.base import CLASSES, predicoes
from tcc_pipeline.analista.motores import MotorLLMDinamico, MotorTfidfSvm, monta_sistema
from tcc_pipeline.analista.registro import carregar_motor

PE, DE, PC = CLASSES


def test_predicoes_seguem_a_ordem_das_classes():
    p = predicoes(np.array([[.2, .7, .1]]), "m", "v")[0]
    assert p.classe == DE and p.confianca == .7 and p.probabilidades[PC] == .1 and p.motor == "m"


def test_motor_tfidf_devolve_o_contrato(tmp_path):
    x = ["requisito ambiguo no produto", "ferramenta ruim no processo", "orcamento cortado pela diretoria"] * 3
    y = [PE, DE, PC] * 3
    arq = tmp_path / "m" / "classificador.joblib"
    arq.parent.mkdir()
    joblib.dump(make_pipeline(TfidfVectorizer(), LinearSVC()).fit(x, y), arq)
    m = MotorTfidfSvm("tfidf_svm", arq, 0.6)
    saida = m.classificar(["orcamento cortado"])
    assert saida[0].classe == PC and abs(sum(saida[0].probabilidades.values()) - 1) < 1e-9 and m.limiar == 0.6
    assert m.classificar([]) == []


class Letras:
    def __init__(self, p):
        self.p, self.chamadas = p, []

    def probabilidades(self, sistema, usuario):
        self.chamadas.append((sistema, usuario))
        return self.p


def _llm(p, idioma="pt", k=2):
    E = np.array([[1., 0.], [.9, .1], [0., 1.]])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return MotorLLMDinamico("qwen3_dinamico", "qwen3:8b", ["mais parecido", "segundo", "distante"], [PE, DE, PC], "x", idioma, None,
                            cliente=Letras(p), E_treino=E, k=k)


@pytest.fixture
def consulta(monkeypatch):
    monkeypatch.setattr("tcc_pipeline.analista.motores.embeddings", lambda enc, textos, *a: np.tile([1., 0.], (len(textos), 1)))


def test_llm_usa_os_vizinhos_e_deixa_o_mais_parecido_por_ultimo(consulta):
    m = _llm([.1, .1, .8])
    assert m.classificar(["um risco"])[0].classe == PC
    sistema, usuario = m.cliente.chamadas[0]
    assert sistema.index("segundo") < sistema.index("mais parecido") and "distante" not in sistema
    assert 'Risco: "um risco"' in usuario


def test_llm_normaliza_probabilidades(consulta):
    p = _llm([.2, .2, .2]).classificar(["x"])[0]
    assert abs(sum(p.probabilidades.values()) - 1) < 1e-9


def test_llm_sem_massa_nas_letras_vira_uniforme(consulta):
    assert _llm([0, 0, 0]).classificar(["x"])[0].confianca == pytest.approx(1 / 3)


def test_prompt_em_ingles_nao_tem_portugues():
    s = monta_sistema([("a risk", "A")], "en")
    assert "Answer: A" in s and "Resposta" not in s and "Engenharia" not in s


def test_motor_inexistente_para_o_idioma_e_recusado():
    with pytest.raises(ValueError):
        carregar_motor("serafim335_logreg", "en")
