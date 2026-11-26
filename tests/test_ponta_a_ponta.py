"""O grafo inteiro nas tres configuracoes, com duble no lugar do LLM. Nao usa GPU."""
import hashlib
import json

import numpy as np
import pytest

from tcc_pipeline.analista.base import CLASSES, predicoes
from tcc_pipeline.bloqueio import ListaBloqueio
from tcc_pipeline.config import carregar_config
from tcc_pipeline.entrada import documento_de_texto
from tcc_pipeline.esquema import Janela
from tcc_pipeline.execucao import montar_grafo, rodar
from tcc_pipeline.extrator.llm import RespostaLLM
from tcc_pipeline.extrator.prompt import C0, carregar_ancoras, montar_prompt
from tcc_pipeline.saida import gravar, relatorio_markdown

CFG = carregar_config()
TEXTO = ("The flight software requirements kept changing late in the project because the customer revised the mission profile, so the "
         "verification tests were repeated and the schedule slipped before the delivery review of the contractor team was held.")
ITEM = {"trecho": "requirements kept changing late in the project", "enunciado": "Por causa do cliente, requisitos podem mudar.", "ancora_id": "A01"}
PIPE = json.dumps({"trata_de_software": True, "riscos": [ITEM]})
RESP_C0 = json.dumps({"trata_de_software": True, "riscos": [ITEM | {"classe": "C"}]})


class Duble:
    digest = "duble"

    def __init__(self, resposta):
        self.resposta, self.sistemas = resposta, []

    def gerar_json(self, sistema, usuario, esquema, opcoes):
        self.sistemas.append(sistema)
        return RespostaLLM(texto=self.resposta, modelo="duble", digest="duble", opcoes=opcoes, tokens_entrada=100)

    def descarrega(self):
        pass


class Fixo:
    nome, versao, limiar = "fixo", "1", .7

    def classificar(self, textos):
        return predicoes(np.tile([.8, .1, .1], (len(textos), 1)), self.nome, self.versao)


META = dict(configuracao="C2", motor="fixo", modelo="duble", idioma="pt", data="2026-11-02")
SEM_BLOQUEIO = ListaBloqueio(set(), [])


def _roda(configuracao, resposta=PIPE, texto=TEXTO, bloqueio=SEM_BLOQUEIO):
    motor = None if configuracao == "C0" else Fixo()
    return rodar(montar_grafo(CFG, Duble(resposta), bloqueio, None, motor, None, configuracao), documento_de_texto(texto), "pt")


@pytest.mark.parametrize("configuracao,classe", [("C1", CLASSES[0]), ("C2", CLASSES[0])])
def test_c1_e_c2_usam_o_motor(configuracao, classe):
    s = _roda(configuracao)
    assert s["riscos_finais"][0].classe == classe and s["riscos_finais"][0].motor == "fixo"
    assert s["contagem"] == dict(extraidos=1, descartados=0, fundidos=0, finais=1, em_revisao=0)


def test_c0_classifica_no_proprio_prompt_e_vai_para_revisao():
    s = _roda("C0", RESP_C0)
    r = s["riscos_finais"][0]
    assert r.classe == CLASSES[2] and r.motor == "c0" and r.motivos_revisao == ["motor_sem_limiar"]


def test_guardrails_valem_no_c0_tambem():
    falso = json.dumps({"trata_de_software": True, "riscos": [ITEM | {"classe": "A", "trecho": "budget overruns were caused by vendor delays"}]})
    s = _roda("C0", falso)
    assert s["riscos_finais"] == [] and s["contagem"]["descartados"] == 1


def test_c1_nao_junta_o_que_o_c2_junta():
    dois = json.dumps({"trata_de_software": True, "riscos": [ITEM, ITEM | {"enunciado": ITEM["enunciado"] + "!"}]})
    assert _roda("C1", dois)["contagem"]["fundidos"] == 0
    assert _roda("C2", dois)["contagem"]["fundidos"] == 1


def test_c1_sem_motor_e_recusado():
    with pytest.raises(ValueError):
        montar_grafo(CFG, Duble(PIPE), SEM_BLOQUEIO, None, None, None, "C1")


def test_c0_prompt_tem_as_classes_e_o_do_extrator_nao():
    c = Duble(RESP_C0)
    rodar(montar_grafo(CFG, c, SEM_BLOQUEIO, None, None, None, "C0"), documento_de_texto(TEXTO), "pt")
    assert "Restrições de Programa" in c.sistemas[0] and "Exemplos" not in c.sistemas[0]
    c = Duble(PIPE)
    rodar(montar_grafo(CFG, c, SEM_BLOQUEIO, None, Fixo(), None, "C2"), documento_de_texto(TEXTO), "pt")
    assert "Restrições de Programa" not in c.sistemas[0]


def test_prompt_do_extrator_continua_congelado_desde_o_piloto():
    anc = carregar_ancoras()
    v = Janela(documento_id="", indice=0, inicio=0, fim=0, texto="")
    h = hashlib.sha256((montar_prompt(v, "en", anc)[0] + montar_prompt(v, "pt", anc)[0]).encode()).hexdigest()
    assert h.startswith("a51620928e48")  # 64 perguntas-ancora


@pytest.mark.parametrize("idioma,frase", [("pt", "Classifique também"), ("en", "Also classify")])
def test_c0_nos_dois_idiomas(idioma, frase):
    v = Janela(documento_id="", indice=0, inicio=0, fim=0, texto="")
    s, _ = C0.montar(v, idioma, None)
    assert frase in s and "A)" in s and "C)" in s


def test_relatorio_organiza_por_classe_e_mostra_guardrails(tmp_path):
    s = _roda("C2")
    j, m = gravar(s, META, tmp_path)
    md = m.read_text()
    assert "## Engenharia de Produto (1)" in md and ITEM["trecho"] in md and "Números dos guardrails" in md and "Confiança não é acerto" in md
    d = json.loads(j.read_text())
    assert d["riscos"][0]["elemento"] is None and d["contagem"]["finais"] == 1 and d["registros_llm"][0]["resposta"] == PIPE
    assert "texto" not in d["documento"]


def test_c0_nao_mostra_confianca_inventada():
    md = relatorio_markdown(_roda("C0", RESP_C0), META | {"configuracao": "C0"})
    assert "confiança não disponível" in md and "confiança 1.00" not in md


def test_documento_sem_risco_tem_relatorio():
    md = relatorio_markdown(_roda("C2", json.dumps({"trata_de_software": False, "riscos": []})), META)
    assert "Nenhum risco" in md and "janela fora de escopo" in md


def test_documento_recusado_tem_relatorio_sem_o_texto():
    s = _roda("C2", bloqueio=ListaBloqueio(set(), [TEXTO]))
    md = relatorio_markdown(s, META)
    assert s["recusado"] and "recusado" in md and "documento bloqueado" in md and "flight software" not in md
