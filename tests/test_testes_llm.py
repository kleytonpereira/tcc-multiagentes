"""O arquivo de testes dos LLMs, com um cliente de brinquedo: nao usa GPU, cofre nem teste neutro."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcc_pipeline.analista.base import CLASSES

_arq = Path(__file__).parent.parent / "scripts" / "testes_llm.py"
_spec = importlib.util.spec_from_file_location("testes_llm", _arq)
tl = importlib.util.module_from_spec(_spec)
sys.modules["testes_llm"] = tl
_spec.loader.exec_module(tl)


class Cliente:
    digest = "brinquedo"

    def __init__(self, resposta=(.7, .2, .1)):
        self.resposta, self.prompts, self.descarregado = list(resposta), [], False

    def probabilidades(self, sistema, usuario):
        self.prompts.append((sistema, usuario))
        return dict(p=self.resposta, segundos=.5, tokens_entrada=100)

    def descarrega(self):
        self.descarregado = True


def _dados(n=30):
    return pd.DataFrame(dict(rid=[f"R{i}" for i in range(n)], origem=["garcia" if i % 3 == 0 else "prata" for i in range(n)],
                             grupo=list(range(n)), dobra=[i % 5 for i in range(n)], classe=[CLASSES[i % 3] for i in range(n)],
                             texto=[f"risco numero {i} do projeto" for i in range(n)]))


def _vetores(n=30):
    E = np.random.default_rng(0).normal(size=(n, 4))
    return E / np.linalg.norm(E, axis=1, keepdims=True)


@pytest.mark.skipif(not tl.TREINO.exists(), reason="sem os dados da selecao")
def test_carregar_dev_deixa_o_cofre_de_fora():
    d = tl.carregar_dev("pt")
    assert len(d) == 588 and set(d.dobra) == set(range(5))
    cofre = pd.read_csv(tl.TREINO, usecols=["rid", "divisao"]).query("divisao == 'cofre'").rid
    assert not set(d.rid) & set(cofre)


@pytest.mark.parametrize("estrategia", ["dinamico", "estatico"])
def test_item_nao_ve_a_propria_dobra_no_prompt(estrategia):
    d, cliente = _dados(), Cliente()
    tl.classificar_itens(d, np.arange(len(d)), estrategia, "pt", cliente, _vetores())
    for u, (sistema, usuario) in enumerate(cliente.prompts):
        exemplos = sistema.split("Exemplos:")[1]
        assert d.texto[u] in usuario
        assert not any(f'"{d.texto[i]}"' in exemplos for i in np.flatnonzero(d.dobra == d.dobra[u]))


def test_quase_duplicata_no_prompt_para_a_rodada():
    d = _dados()
    d.loc[d.dobra == 1, "grupo"] = d.grupo[0]     # mesmo grupo em duas dobras: a checagem precisa disparar
    with pytest.raises(AssertionError, match="vazamento"):
        tl.classificar_itens(d, np.array([0]), "estatico", "pt", Cliente(), None)


def test_amostra_e_repetivel_e_proporcional():
    d = _dados(300)
    a = tl.sortear(d, 30)
    assert (a == tl.sortear(d, 30)).all() and len(a) == 30
    assert d.classe[a].value_counts().min() >= 8
    assert len(tl.sortear(d, None)) == 300


def test_sem_letra_vira_uniforme_e_e_contado():
    d = _dados()
    p = tl.classificar_itens(d, np.arange(5), "estatico", "pt", Cliente((0, 0, 0)), None)
    assert p.sem_letra.all() and np.allclose(p[CLASSES].to_numpy(), 1 / 3)


def test_medir_contas_conferidas_a_mao():
    y = [CLASSES[0]] * 4 + [CLASSES[1]] * 4 + [CLASSES[2]] * 2
    P = np.array([[.8, .1, .1]] * 3 + [[.3, .6, .1]] + [[.1, .8, .1]] * 4 + [[.1, .1, .8]] + [[.5, .4, .1]])
    pred = pd.DataFrame(P, columns=CLASSES).assign(rid="x", origem=["garcia"] * 5 + ["prata"] * 5, classe=y, sem_letra=False, segundos=1.0, tokens_entrada=10)
    pred["rid"] = [f"nao_existe_{i}" for i in range(10)]
    m = tl.medir(pred, "m", "dinamico", "pt")
    assert m["acc"] == pytest.approx(.8)
    assert m["top2"] == pytest.approx(.9)        # so o ultimo item, da classe 3, fica fora das 2 primeiras
    assert m["garcia_n"] == 5 and m["prata_n"] == 5
    assert m["matriz"] == [[3, 1, 0], [0, 4, 0], [1, 0, 1]]
    assert "e5_f1" not in m                      # sem referencia nesses itens, nao inventa comparacao


def test_ece_e_zero_quando_confianca_e_acerto_batem():
    assert tl.ece(np.array([1.0, 1.0]), np.array([True, True])) == 0
    assert tl.ece(np.array([.9, .9]), np.array([False, False])) == pytest.approx(.9)


def test_grafo_percorre_todas_as_combinacoes(tmp_path, monkeypatch):
    monkeypatch.setattr(tl, "carregar_dev", lambda idioma: _dados())
    clientes = []

    def novo(modelo):
        clientes.append(Cliente())
        return clientes[-1]
    grafo = tl.construir_grafo(tmp_path / "saida", tmp_path / "cache", 15, 1, novo, lambda enc, t: _vetores())
    r = tl.rodar_testes(grafo, "classificacao", tl.combinacoes("classificacao", ["a", "b"], ["dinamico", "estatico"], ["pt"]))
    assert len(r["resultados"]) == 4 and {x["modelo"] for x in r["resultados"]} == {"a", "b"}
    assert all(c.descarregado for c in clientes) and len(clientes) == 4     # um modelo por vez na GPU
    assert (tmp_path / "saida" / "RELATORIO.md").exists() and (tmp_path / "saida" / "resultados.csv").exists()
    assert "Amostra parcial" in r["relatorio"] and "Só o Garcia tem referência humana" in r["relatorio"]
    assert len(pd.read_csv(tmp_path / "saida" / "resultados.csv")) == 4


def test_extracao_nao_fala_em_acerto(tmp_path, monkeypatch):
    linhas = [dict(modelo="a", idioma="pt", documento="d", janelas=2, riscos=3, json_invalido=0, janelas_perdidas=0, trechos_nao_encontrados=1, fora_de_escopo=1, segundos=60.0)]
    monkeypatch.setattr(tl, "extrair_relatorios", lambda *a: linhas)
    monkeypatch.setattr(tl.pd, "read_csv", lambda *a, **k: pd.DataFrame(dict(id=["d"])))
    grafo = tl.construir_grafo(tmp_path / "s", tmp_path / "c", None, 1)
    r = tl.rodar_testes(grafo, "extracao", tl.combinacoes("extracao", ["a"], [], ["pt"]))
    assert r["resultados"][0]["riscos"] == 3 and "Não há gabarito" in r["relatorio"]


def test_cliente_recusa_modelo_nao_instalado(tmp_path):
    ollama = pytest.importorskip("ollama")
    try:
        ollama.Client(timeout=2).list()
    except Exception:
        pytest.skip("Ollama fora do ar")
    with pytest.raises(ValueError, match="nao esta instalado"):
        tl.ClienteLetras("modelo-que-nao-existe:1b", tmp_path)
