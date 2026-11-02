"""A aplicacao com executor de brinquedo: nao usa GPU nem LLM. Documentos daqui sao so teste de software."""
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tcc_pipeline.analista.base import CLASSES
from tcc_pipeline.avaliacao import COLUNAS_AUDITORIA, COLUNAS_JANELAS, resultado_auditoria
from tcc_pipeline.web import fila as fila_mod
from tcc_pipeline.web.app import criar_app
from tcc_pipeline.web.banco import Banco

PE, DE, PC = CLASSES
PERIGOSO = '<script>alert("x")</script>'


def _risco(i, classe=PE, enunciado=None, revisao=False, motivos=()):
    return dict(id=i, enunciado=enunciado or f"Enunciado {i}", trechos=[f"Trecho {i} {PERIGOSO}"], janelas=[0], classe=classe, confianca=.8, revisao=revisao, motivos_revisao=list(motivos), fundidos=1, possiveis_duplicatas=[])


@dataclass
class Saida:
    estado: dict
    pasta: Path


class Falso:
    """Grava um resultado no formato real, sem rodar a pipeline."""

    def __init__(self, base, riscos=None, recusado=False, erro=None):
        self.base, self.riscos, self.recusado, self.erro, self.chamadas = base, riscos or [_risco("R001"), _risco("R002", DE, revisao=True, motivos=["confianca_baixa"])], recusado, erro, []

    def __call__(self, doc, configuracao, motor, idioma, ao_concluir_no=None):
        if self.erro:
            raise self.erro
        self.chamadas.append((doc.texto, configuracao, motor, idioma))
        for n in ("g1", "extrator"):
            ao_concluir_no(n)
        pasta = self.base / f"r{len(self.chamadas)}"
        pasta.mkdir(parents=True)
        cont = dict(extraidos=len(self.riscos), descartados=0, fundidos=0, finais=len(self.riscos), em_revisao=sum(r["revisao"] for r in self.riscos))
        ev = [dict(ponto="G1", regra="lista_de_bloqueio", acao="recusou", detalhe="", contagem=1)] if self.recusado else []
        (pasta / "resultado.json").write_text(json.dumps(dict(documento=dict(hash=doc.hash), recusado=self.recusado, contagem=None if self.recusado else cont,
                                                              eventos_por_regra={"G3:confianca_baixa": 1}, eventos=ev, riscos=[] if self.recusado else self.riscos, registros_llm=[])))
        (pasta / "relatorio.md").write_text("# relatorio")
        return Saida(dict(recusado=self.recusado, contagem=None if self.recusado else cont), pasta)


@pytest.fixture
def ambiente(tmp_path):
    def criar(executar=None, ocupada=lambda: False):
        banco = Banco(tmp_path / "app.db")
        ex = executar or Falso(tmp_path / "saidas")
        app = criar_app(banco, ex, ocupada, tmp_path / "aud", tmp_path / "up", hosts_extras={"testserver"}, iniciar_fila=False)
        return TestClient(app), app.state.trabalhador, ex, banco
    return criar


def _envia_texto(c, texto="Um relatorio qualquer.", **extra):
    return c.post("/executar", data=dict(tipo="texto", texto=texto) | extra, follow_redirects=False)


# ---------------------------------------------------------- nova execucao e fila
def test_texto_colado_entra_na_fila_roda_e_mostra_resultado(ambiente):
    c, t, ex, _ = ambiente()
    r = _envia_texto(c)
    assert r.status_code == 303 and r.headers["location"] == "/execucoes/1"
    assert "Na fila" in c.get("/execucoes/1").text
    assert t.processar_um() and ex.chamadas[0] == ("Um relatorio qualquer.", "C2", "e5_logreg", "pt")
    p = c.get("/execucoes/1").text
    assert "Engenharia de Produto (1)" in p and "Ambiente de Desenvolvimento (1)" in p and "Enunciado R001" in p and "confiança abaixo do limiar" in p and "Números dos guardrails" in p


def test_arquivo_enviado_vira_documento_e_e_apagado_depois(ambiente, tmp_path):
    c, t, ex, _ = ambiente()
    r = c.post("/executar", data=dict(tipo="arquivo"), files=dict(arquivo=("../../fora.txt", b"conteudo do arquivo")), follow_redirects=False)
    assert r.status_code == 303
    assert list((tmp_path / "up").iterdir())
    assert not (tmp_path.parent / "fora.txt").exists()
    t.processar_um()
    assert ex.chamadas[0][0] == "conteudo do arquivo" and not list((tmp_path / "up").iterdir())
    assert "fora.txt" in c.get("/historico").text


@pytest.mark.parametrize("dados,arquivo,msg", [
    (dict(tipo="arquivo"), ("a.xlsx", b"x"), "não suportado"),
    (dict(tipo="texto", texto="   "), None, "Cole um texto"),
    (dict(tipo="lote", lote="abc"), None, "número do relatório"),
    (dict(tipo="texto", texto="x", idioma="en", motor="serafim335_logreg"), None, "não existe para o idioma"),
    (dict(tipo="texto", texto="x", configuracao="C9"), None, "inválido"),
    (dict(tipo="outro"), None, "inválido"),
])
def test_entrada_invalida_explica_o_problema_sem_criar_execucao(ambiente, dados, arquivo, msg):
    c, _, _, b = ambiente()
    r = c.post("/executar", data=dados, files=dict(arquivo=arquivo) if arquivo else None)
    assert r.status_code == 400 and msg in r.text and b.execucoes() == []


def test_sem_escolher_o_tipo_vale_o_campo_preenchido(ambiente):
    c, t, ex, b = ambiente()
    assert c.post("/executar", data=dict(texto="colado aqui"), follow_redirects=False).status_code == 303
    assert b.execucao(1)["tipo"] == "texto"
    assert c.post("/executar", data=dict(lote="1489"), follow_redirects=False).status_code == 303
    assert b.execucao(2)["tipo"] == "lote"


@pytest.mark.parametrize("dados,msg", [(dict(), "um dos três"), (dict(texto="x", lote="1"), "só um")])
def test_nenhum_ou_dois_campos_explica_o_problema(ambiente, dados, msg):
    c, _, _, b = ambiente()
    r = c.post("/executar", data=dados)
    assert r.status_code == 400 and msg in r.text and b.execucoes() == []


def test_c0_nao_usa_motor_nem_mostra_confianca(ambiente):
    c, t, ex, _ = ambiente()
    _envia_texto(c, configuracao="C0", motor="tfidf_svm")
    t.processar_um()
    assert ex.chamadas[0][2] is None
    p = c.get("/execucoes/1").text
    assert "Confiança não disponível" in p and "Confiança 0.80" not in p


def test_uma_execucao_por_vez_em_ordem(ambiente):
    c, t, ex, b = ambiente()
    _envia_texto(c, texto="primeiro")
    _envia_texto(c, texto="segundo")
    assert b.posicao_na_fila(2) == 2
    t.processar_um()
    assert [x[0] for x in ex.chamadas] == ["primeiro"] and b.execucao(2)["estado"] == "na_fila" and b.posicao_na_fila(2) == 1
    t.processar_um()
    assert [x[0] for x in ex.chamadas] == ["primeiro", "segundo"]


def test_gpu_ocupada_por_experimento_faz_esperar(ambiente):
    ocupada = [True]
    c, t, ex, b = ambiente(ocupada=lambda: ocupada[0])
    assert "GPU está ocupada" in c.get("/").text
    _envia_texto(c)
    assert not t.processar_um() and ex.chamadas == []
    assert "Aguardando a GPU" in c.get("/execucoes/1").text
    ocupada[0] = False
    assert t.processar_um() and len(ex.chamadas) == 1


def test_detector_de_gpu_nao_acha_a_si_mesmo():
    assert isinstance(fila_mod.gpu_ocupada(), bool)


def test_progresso_mostra_os_nos_ja_concluidos(ambiente):
    c, _, _, b = ambiente()
    _envia_texto(c)
    b.atualizar(1, estado="rodando", no_atual="extrator")
    p = c.get("/execucoes/1").text
    assert "✓ G1, entrada" in p and "✓ Extrator" in p and "○ Analista" in p and 'http-equiv="refresh"' in p


def test_erro_na_execucao_aparece_na_tela_e_a_fila_segue(ambiente, tmp_path):
    c, t, _, _ = ambiente(executar=Falso(tmp_path / "s", erro=ValueError("explodiu")))
    _envia_texto(c)
    assert t.processar_um()
    assert "explodiu" in c.get("/execucoes/1").text and not list((tmp_path / "up").iterdir())


def test_reiniciar_marca_o_que_estava_rodando(ambiente):
    c, _, _, b = ambiente()
    _envia_texto(c)
    b.atualizar(1, estado="rodando")
    b.marcar_interrompidas()
    assert "reiniciada" in c.get("/execucoes/1").text


def test_documento_recusado_mostra_o_motivo_e_nao_o_texto(ambiente, tmp_path):
    c, t, _, _ = ambiente(executar=Falso(tmp_path / "s", recusado=True))
    _envia_texto(c, texto="texto secreto do teste neutro")
    t.processar_um()
    p = c.get("/execucoes/1").text
    assert "recusado" in p and "documento bloqueado" in p and "texto secreto" not in p and not list((tmp_path / "up").iterdir())


# ---------------------------------------------------------- saida segura (LLM05)
def test_texto_do_documento_e_do_llm_e_escapado(ambiente, tmp_path):
    ex = Falso(tmp_path / "s", riscos=[_risco("R001", enunciado=f"Risco {PERIGOSO}")])
    c, t, _, _ = ambiente(executar=ex)
    _envia_texto(c)
    t.processar_um()
    p = c.get("/execucoes/1").text
    assert PERIGOSO not in p and "&lt;script&gt;" in p


def test_nome_de_arquivo_malicioso_e_escapado(ambiente):
    c, _, _, _ = ambiente()
    c.post("/executar", data=dict(tipo="arquivo"), files=dict(arquivo=(f"{PERIGOSO}.txt", b"x")))
    assert "<script>" not in c.get("/historico").text


def test_acesso_de_fora_e_recusado(ambiente):
    c, _, _, b = ambiente()
    assert c.get("/", headers=dict(host="malicioso.example")).status_code == 403
    assert c.get("/", headers=dict(host="127.0.0.1:8765")).status_code == 200
    r = c.post("/executar", data=dict(tipo="texto", texto="x"), headers=dict(host="127.0.0.1:8765", origin="https://malicioso.example"))
    assert r.status_code == 403 and b.execucoes() == []


# ---------------------------------------------------------- revisao
def test_revisao_acumula_e_nao_apaga_a_anterior(ambiente):
    c, t, _, b = ambiente()
    _envia_texto(c)
    t.processar_um()
    c.post("/execucoes/1/riscos/R001/revisao", data=dict(acao="confirmar"))
    c.post("/execucoes/1/riscos/R001/revisao", data=dict(acao="corrigir", classe=PC, comentario="mudei de ideia"))
    h = b.revisoes(1)["R001"]
    assert [x["acao"] for x in h] == ["corrigir", "confirmar"]
    p = c.get("/execucoes/1").text
    assert "Classe corrigida" in p and "mudei de ideia" in p and "2 decisões" in p


def test_revisao_invalida_e_recusada(ambiente):
    c, t, _, b = ambiente()
    _envia_texto(c)
    t.processar_um()
    assert c.post("/execucoes/1/riscos/R001/revisao", data=dict(acao="corrigir")).status_code == 400
    assert c.post("/execucoes/1/riscos/R001/revisao", data=dict(acao="apagar")).status_code == 400
    assert c.post("/execucoes/1/riscos/R999/revisao", data=dict(acao="confirmar")).status_code == 404
    assert b.revisoes(1) == {}


def test_filtro_mostra_so_os_marcados(ambiente):
    c, t, _, _ = ambiente()
    _envia_texto(c)
    t.processar_um()
    p = c.get("/execucoes/1?so_revisao=true").text
    assert "Enunciado R002" in p and "Enunciado R001" not in p


def test_baixar_as_duas_saidas(ambiente):
    c, t, _, _ = ambiente()
    _envia_texto(c)
    t.processar_um()
    assert c.get("/execucoes/1/baixar/md").text == "# relatorio"
    assert "riscos" in c.get("/execucoes/1/baixar/json").json()
    assert c.get("/execucoes/1/baixar/outro").status_code == 404
    assert c.get("/execucoes/99").status_code == 404


# ---------------------------------------------------------- historico e comparacao
def test_historico_lista_com_os_numeros(ambiente):
    c, t, _, _ = ambiente()
    assert "Nenhuma execução" in c.get("/historico").text
    _envia_texto(c)
    t.processar_um()
    p = c.get("/historico").text
    assert "Texto colado" in p and "Concluída" in p


def test_comparar_cruza_pelo_enunciado_mesmo_com_ids_diferentes(ambiente, tmp_path):
    class Dois(Falso):
        def __call__(self, doc, *a, **k):
            n = len(self.chamadas)
            self.riscos = [_risco("R001", PE, "Comum"), _risco("R002", DE, "So em A")] if n == 0 else [_risco("R002", DE, "comum!"), _risco("R001", PE, "So em B")]
            return super().__call__(doc, *a, **k)
    c, t, _, _ = ambiente(executar=Dois(tmp_path / "s"))
    _envia_texto(c, motor="e5_logreg")
    _envia_texto(c, motor="tfidf_svm")
    t.processar_um(); t.processar_um()
    p = c.get("/comparar?a=1&b=2").text
    assert "Mesmos enunciados (1), com a mesma classe em 0" in p and "Diferente" in p and "So em A" in p and "So em B" in p and "Concordar não é acertar" in p


def test_comparar_avisa_quando_os_documentos_sao_diferentes(ambiente):
    c, t, _, _ = ambiente()
    _envia_texto(c, texto="um")
    _envia_texto(c, texto="dois")
    t.processar_um(); t.processar_um()
    assert "documentos são diferentes" in c.get("/comparar?a=1&b=2").text


# ---------------------------------------------------------- auditoria
@pytest.fixture
def planilhas(tmp_path):
    a = tmp_path / "aud"
    a.mkdir()
    pd.DataFrame([{**dict.fromkeys(COLUNAS_AUDITORIA, ""), "n": i, "enunciado": f"E{i}", "trecho": f"T{i}"} for i in (1, 2)]).to_csv(a / "planilha_auditoria.csv", index=False)
    pd.DataFrame([{**dict.fromkeys(COLUNAS_JANELAS, ""), "n": 1, "texto": "janela"}]).to_csv(a / "planilha_janelas.csv", index=False)
    pd.DataFrame(dict(n=[1, 2], idioma="en", configuracao=["C0", "C1"], documento="SEGREDO-DOC", id="R", enunciado=["E1", "E2"])).to_csv(a / "chave_auditoria_NAO_ABRIR.csv", index=False)
    return a


RESP = dict(c1_evento_incerto_com_causa="S", c2_desenvolvimento_de_software="S", c3_risco_unico="N", classe_humana="B", observacao="ok")


def test_sem_planilha_a_tela_explica(ambiente):
    c, _, _, _ = ambiente()
    assert "ainda não foi gerada" in c.get("/auditoria").text
    assert c.get("/auditoria/enunciados/1").status_code == 404


def test_tela_e_cega(ambiente, planilhas):
    c, _, _, _ = ambiente()
    p = c.get("/auditoria/enunciados/1").text
    assert "E1" in p and "T1" in p
    assert "SEGREDO-DOC" not in p and "C0" not in p


def test_auditoria_inteira_gera_o_csv_que_a_analise_le(ambiente, planilhas):
    c, _, _, _ = ambiente()
    r = c.post("/auditoria/enunciados/1", data=RESP, follow_redirects=False)
    assert r.headers["location"] == "/auditoria/enunciados/2"
    assert "Sim" in c.get("/auditoria/enunciados/1").text
    assert c.post("/auditoria/enunciados/concluir").status_code == 400
    assert c.post("/auditoria/enunciados/2", data=RESP | dict(c3_risco_unico="S"), follow_redirects=False).headers["location"] == "/auditoria"
    assert "Concluir e gravar" in c.get("/auditoria").text
    assert c.post("/auditoria/enunciados/concluir", follow_redirects=False).status_code == 303
    p = pd.read_csv(planilhas / "auditoria_preenchida.csv", keep_default_na=False)
    assert list(p.columns) == COLUNAS_AUDITORIA and p.classe_humana.tolist() == ["B", "B"]
    t = resultado_auditoria(p, pd.read_csv(planilhas / "chave_auditoria_NAO_ABRIR.csv"))
    assert t.aceitos.sum() == 1


def test_resposta_incompleta_e_recusada(ambiente, planilhas):
    c, _, _, b = ambiente()
    assert c.post("/auditoria/enunciados/1", data=dict(c1_evento_incerto_com_causa="S")).status_code == 400
    assert c.post("/auditoria/enunciados/1", data=RESP | dict(classe_humana="Z")).status_code == 400
    assert b.respostas("enunciados") == {}


def test_depois_de_concluir_as_respostas_nao_mudam(ambiente, planilhas):
    c, _, _, _ = ambiente()
    c.post("/auditoria/janelas/1", data=dict(trata_de_desenvolvimento_de_software="S"))
    c.post("/auditoria/janelas/concluir")
    assert c.post("/auditoria/janelas/1", data=dict(trata_de_desenvolvimento_de_software="N")).status_code == 409
    assert pd.read_csv(planilhas / "janelas_preenchida.csv").trata_de_desenvolvimento_de_software.tolist() == ["S"]


def test_planilha_inexistente_e_404(ambiente, planilhas):
    assert ambiente()[0].get("/auditoria/outra/1").status_code == 404
