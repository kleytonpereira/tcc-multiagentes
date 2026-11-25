"""Sem o corpus (que fica fora do repositório, por licença), os testes que dependem dele são pulados, e não falham."""
import pytest

from tcc_pipeline import corpus

TEM_DADOS = (corpus.EXPERIMENTOS / "datasets-sei").exists() and corpus.DADOS.exists()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    resultado = yield
    rel = resultado.get_result()
    if not TEM_DADOS and rel.failed and call.excinfo is not None and call.excinfo.errisinstance(FileNotFoundError):
        rel.outcome = "skipped"
        rel.longrepr = (str(item.path), item.location[1] or 0, "Skipped: depende dos dados, que ficam fora do repositório")
