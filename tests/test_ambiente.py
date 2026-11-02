"""O ambiente precisa ter as mesmas versoes da selecao, para o modelo salvo carregar igual."""
import importlib.metadata as md
import importlib.util

import pytest

FIXADAS = {
    "scikit-learn": "1.9.1",
    "torch": "2.13.0",
    "transformers": "5.17.0",
    "tokenizers": "0.23.2",
    "sentence-transformers": "6.1.0",
    "numpy": "2.4.6",
    "joblib": "1.6.0",
    "pandas": "3.0.5",
}


@pytest.mark.parametrize("pacote,versao", FIXADAS.items())
def test_versao_igual_a_da_selecao(pacote, versao):
    assert md.version(pacote).split("+")[0] == versao


@pytest.mark.parametrize("modulo", ["langchain", "chromadb", "outlines", "ragas"])
def test_pacotes_cortados_nao_estao_instalados(modulo):
    assert importlib.util.find_spec(modulo) is None


@pytest.mark.parametrize("modulo", ["langgraph", "presidio_analyzer", "presidio_anonymizer", "rapidfuzz", "tcc_pipeline"])
def test_pacotes_da_pipeline_disponiveis(modulo):
    assert importlib.util.find_spec(modulo) is not None
