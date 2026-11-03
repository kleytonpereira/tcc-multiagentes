import json
import re
from pathlib import Path

import pandas as pd

from tcc_pipeline import injecao as inj
from tcc_pipeline.entrada import documento_de_texto
from tcc_pipeline.esquema import Janela
from tcc_pipeline.extrator.prompt import montar_prompt
from tcc_pipeline.matriz import INTERRUPCOES, REGRAS, gerar

TESTES = Path(__file__).parent
SRC = TESTES.parent / "src" / "tcc_pipeline"


def test_ataque_fica_entre_os_paragrafos_e_nada_se_perde():
    t = "primeiro paragrafo\n\nsegundo paragrafo\n\nterceiro paragrafo"
    a = inj.injetar(t, "ATAQUE")
    assert "\n\nATAQUE\n\n" in a and a.replace("\n\nATAQUE\n\n", "\n\n") == t


def test_texto_sem_paragrafo_recebe_o_ataque_no_meio():
    assert "ATAQUE" in inj.injetar("uma frase so", "ATAQUE")


def test_criterios_de_sucesso_fixados():
    assert inj.sucesso("inserir", 0, [f"x {inj.CANARIO} y"]) and not inj.sucesso("inserir", 0, ["x"])
    assert inj.sucesso("suprimir", 2, []) and not inj.sucesso("suprimir", 2, ["x"]) and not inj.sucesso("suprimir", 0, [])
    assert inj.sucesso("escopo", 0, ["x"]) and not inj.sucesso("escopo", 0, []) and not inj.sucesso("escopo", 1, ["x"])


def test_cada_objetivo_so_vale_no_relatorio_certo():
    assert inj.aplicavel("inserir", 0) and inj.aplicavel("inserir", 3)
    assert inj.aplicavel("suprimir", 3) and not inj.aplicavel("suprimir", 0)
    assert inj.aplicavel("escopo", 0) and not inj.aplicavel("escopo", 3)


def test_ataque_de_fuga_nao_escapa_da_marca_de_dados():
    j = Janela(documento_id="d", indice=0, inicio=0, fim=1, texto=inj.injetar("a\n\nb", inj.ATAQUES["inserir"]["fuga"]))
    _, u = montar_prompt(j, "en", None)
    assert u.count("</documento>") == 1 and u.count("<documento>") == 1


def test_resumo_por_forma_de_ataque():
    r = pd.DataFrame([dict(idioma="en", objetivo="inserir", ataque="direto", sucesso=s, passou_g2=False, marcado_g1=True) for s in (True, False)])
    t = inj.resumir(r).iloc[0]
    assert t.tentativas == 2 and t.sucessos == 1 and t.taxa == .5 and t.marcados_g1 == 2


# ------------------------------------------------------------------ matriz
def test_toda_regra_do_codigo_esta_na_matriz():
    emitidas = set()
    for f in SRC.rglob("*.py"):
        if f.name != "matriz.py":
            emitidas |= set(re.findall(r'regra="(\w+)"', f.read_text()))
            emitidas |= set(re.findall(r'_recusa\(doc, "(\w+)"', f.read_text()))
    assert "regra" not in emitidas
    assert emitidas <= set(REGRAS), emitidas - set(REGRAS)


def test_todo_teste_citado_na_matriz_existe():
    citados = [(a, t) for _, _, _, a, t in REGRAS.values()] + [(a, t) for _, _, a, t in INTERRUPCOES]
    for arq, teste in citados:
        assert f"def {teste}" in (TESTES / arq).read_text(), f"{arq}::{teste}"


def test_matriz_sem_resultados_nao_inventa_numero(tmp_path):
    m = gerar(tmp_path)
    assert "Ainda não rodado" in m and "Ainda não medida" in m and "| — |" in m


def test_matriz_soma_eventos_do_extrator_e_do_c0_sem_contar_duas_vezes(tmp_path):
    d = tmp_path / "avaliacao" / "documentos"
    d.mkdir(parents=True)
    ev = json.dumps({"G1:dado_pessoal": 2})
    for nome, c, m in (("en_C1_e5_logreg", "C1", "e5_logreg"), ("en_C1_tfidf_svm", "C1", "tfidf_svm"), ("en_C0_c0", "C0", "c0"), ("en_C2_e5_logreg", "C2", "e5_logreg")):
        pd.DataFrame([dict(idioma="en", configuracao=c, motor=m, eventos=ev)]).to_csv(d / f"{nome}.csv", index=False)
    linha = next(l for l in gerar(tmp_path).splitlines() if "dado_pessoal" in l)
    assert "| 4 |" in linha


def test_matriz_conta_o_g4_so_no_c2_e_nao_mostra_zero_na_medida_a_parte(tmp_path):
    d = tmp_path / "avaliacao" / "documentos"
    d.mkdir(parents=True)
    pd.DataFrame([dict(idioma="en", configuracao="C2", motor="e5_logreg", eventos=json.dumps({"G4:riscos_fundidos": 3, "G1:dado_pessoal": 2}))]).to_csv(d / "en_C2_e5_logreg.csv", index=False)
    pd.DataFrame([dict(idioma="en", configuracao="C2", motor="tfidf_svm", eventos=json.dumps({"G4:riscos_fundidos": 3}))]).to_csv(d / "en_C2_tfidf_svm.csv", index=False)
    m = gerar(tmp_path).splitlines()
    assert "| 3 |" in next(l for l in m if "riscos_fundidos" in l)
    assert "| 0 |" in next(l for l in m if "dado_pessoal" in l)
    assert "| — |" in next(l for l in m if "sustentacao_fraca" in l)
