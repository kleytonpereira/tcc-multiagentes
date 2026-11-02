"""O modelo salvo no Python 3.14 da selecao precisa dar as mesmas probabilidades no Python 3.12 do projeto."""
import json

import numpy as np
import pandas as pd
import pytest

from tcc_pipeline.analista.base import CLASSES
from tcc_pipeline.analista.registro import FINAL, carregar_motor

PARIDADE = FINAL / "paridade.json"
pytestmark = pytest.mark.skipif(not PARIDADE.exists(), reason="rode selecao/extensao_pipeline.py exportar")
MOTORES = {"e5_logreg": "multilingual-e5-base + LogReg", "serafim335_logreg": "Serafim-335m + LogReg",
           "tfidf_svm": "TF-IDF palavras + SVM linear"}


@pytest.mark.parametrize("motor,nome", MOTORES.items())
def test_mesmas_probabilidades_entre_os_ambientes(motor, nome):
    ref = json.loads(PARIDADE.read_text())
    assert ref["classes"] == CLASSES
    t = pd.read_csv(FINAL / "treino.csv").set_index("rid")
    textos = t.loc[ref["rids"], "texto_pt"].astype(str).tolist()
    saida = carregar_motor(motor, "pt").classificar(textos)
    P = np.array([[p.probabilidades[c] for c in CLASSES] for p in saida])
    R = np.array(ref["probabilidades"][nome])
    # selecao na GPU e pipeline na CPU: diferenca numerica pequena e esperada, mudanca de classe nao
    assert np.abs(P - R).max() < 1e-3
    assert (P.argmax(1) == R.argmax(1)).all()
