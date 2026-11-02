import json

import pandas as pd
import pytest

from tcc_pipeline import avaliacao as av

PE, DE = "Product Engineering", "Development Environment"


def _risco(doc, i, idioma="en", configuracao="C1", motor="e5_logreg", classe=PE, ancora="A01", motivos=()):
    return dict(documento=doc, id=f"R{i:03d}", idioma=idioma, configuracao=configuracao, motor=motor, enunciado=f"enunciado {doc} {i} {idioma} {configuracao}", trechos=[f"trecho {doc} {i}"],
                janelas=[0], ancora_id=ancora, classe=classe, probabilidades={}, confianca=.9, revisao=bool(motivos), motivos_revisao=list(motivos), fundidos=1, possiveis_duplicatas=[])


def _riscos():
    out = []
    for idioma in ("en", "pt"):
        for configuracao, motor in (("C0", "c0"), ("C1", "e5_logreg")):
            for d in range(10):
                out += [_risco(f"d{d}", i, idioma, configuracao, motor) for i in range(5)]
    return pd.DataFrame(out)


def test_amostra_tem_15_por_celula_e_teto_por_relatorio():
    p, k = av.amostra_auditoria(_riscos())
    assert len(p) == 60 and (k.groupby(["idioma", "configuracao"]).size() == 15).all()
    assert (k.groupby(["idioma", "configuracao", "documento"]).size() <= 3).all()


def test_planilha_e_cega():
    p, _ = av.amostra_auditoria(_riscos())
    assert list(p.columns) == av.COLUNAS_AUDITORIA
    assert not {"configuracao", "motor", "classe", "confianca", "idioma", "documento"} & set(p.columns)
    assert "classe_humana" in p.columns and (p.classe_humana == "").all()


def test_amostra_e_reproduzivel_e_nao_vem_em_blocos():
    a, ka = av.amostra_auditoria(_riscos())
    b, _ = av.amostra_auditoria(_riscos())
    assert a.equals(b)
    assert ka.configuracao.head(15).nunique() == 2


def test_amostra_nao_quebra_com_poucos_riscos():
    p, k = av.amostra_auditoria(pd.DataFrame([_risco("d0", i) for i in range(5)] + [_risco("d0", i, configuracao="C0", motor="c0") for i in range(2)]))
    assert len(p) == 5 and len(k) == 5


def test_wilson_conhecido():
    lo, hi = av.wilson(8, 10)
    assert lo == pytest.approx(.490, abs=.01) and hi == pytest.approx(.943, abs=.01)
    assert av.wilson(0, 0) == (0.0, 1.0)


def _preenchida(valores):
    return pd.DataFrame({"n": range(1, len(valores) + 1), "enunciado": "x", "trecho": "y", "c1_evento_incerto_com_causa": valores,
                         "c2_desenvolvimento_de_software": "S", "c3_risco_unico": "s", "classe_humana": "", "observacao": ""})


def test_resultado_exige_os_tres_criterios():
    chave = pd.DataFrame(dict(n=[1, 2], idioma="en", configuracao="C1", documento="d", id="R", enunciado="e"))
    r = av.resultado_auditoria(_preenchida(["S", "N"]), chave)
    assert r.iloc[0].aceitos == 1 and r.iloc[0].precisao == .5


def test_resultado_recusa_planilha_incompleta():
    chave = pd.DataFrame(dict(n=[1], idioma="en", configuracao="C1", documento="d", id="R", enunciado="e"))
    with pytest.raises(ValueError, match="sem S ou N"):
        av.resultado_auditoria(_preenchida([""]), chave)


def _docs():
    ev = json.dumps({"G2:janela_fora_de_escopo": 2, "G1:dado_pessoal": 1})
    base = dict(erro=float("nan"), recusado=False, palavras=10, janelas=2, chamadas=2, segundos_llm=3600.0, segundos=1.0, tokens_entrada=5, tokens_saida=5, extraidos=2, descartados=0, em_revisao=1, eventos=ev)
    return pd.DataFrame([base | dict(documento="d1", idioma="en", configuracao="C1", motor="e5_logreg", fundidos=0, finais=2),
                         base | dict(documento="d2", idioma="en", configuracao="C1", motor="e5_logreg", fundidos=0, finais=0),
                         base | dict(documento="d1", idioma="en", configuracao="C2", motor="e5_logreg", fundidos=1, finais=1)])


def test_tabela_de_extracao_conta_uma_vez_e_soma_eventos():
    t = av.extracao(_docs()).iloc[0]
    assert t.relatorios == 2 and t.riscos == 2 and t.com_risco == 1 and t.eventos_fora_de_escopo == 4 and t.dados_pessoais == 2 and t.horas_llm == 2 and t.erros == 0


def _mesmo(doc, i, motor, classe, id_):
    return _risco(doc, i, motor=motor, classe=classe) | dict(enunciado=f"enunciado {i}", id=id_)


def test_concordancia_cruza_pelo_enunciado_mesmo_com_ids_diferentes():
    r = pd.DataFrame([_mesmo("d", 1, "e5_logreg", PE, "R001"), _mesmo("d", 2, "e5_logreg", DE, "R002"),
                      _mesmo("d", 2, "tfidf_svm", DE, "R001"), _mesmo("d", 1, "tfidf_svm", PE, "R002"), _mesmo("d", 3, "tfidf_svm", PE, "R003")])
    c = av.concordancia(r).iloc[0]
    assert c.n == 2 and c.concordancia == 1


def test_ancora_conta_elemento_e_ausente():
    t = av.cobertura(pd.DataFrame([_risco("d", 1, ancora="A01"), _risco("d", 2, ancora=None)])).iloc[0]
    assert t.elementos_no_total == 1 and t.sem_ancora == 1


def test_classe_humana_mede_cada_motor_nos_mesmos_enunciados():
    ris = pd.DataFrame([_mesmo("d", 1, "e5_logreg", PE, "R001"), _mesmo("d", 1, "tfidf_svm", DE, "R001"), _mesmo("d", 2, "e5_logreg", PE, "R002"), _mesmo("d", 2, "tfidf_svm", PE, "R002")])
    chave = pd.DataFrame(dict(n=[1, 2], idioma="en", configuracao="C1", documento="d", id="R", enunciado=["enunciado 1", "enunciado 2"]))
    pre = pd.DataFrame(dict(n=[1, 2], classe_humana=["a", "A"]))
    t = av.resultado_classe(pre, chave, ris).set_index("motor")
    assert t.loc["e5_logreg", "acertos"] == 2 and t.loc["tfidf_svm", "acertos"] == 1


def test_classe_em_branco_fica_fora_da_conta():
    ris = pd.DataFrame([_mesmo("d", 1, "e5_logreg", PE, "R001")])
    chave = pd.DataFrame(dict(n=[1], idioma="en", configuracao="C1", documento="d", id="R", enunciado=["enunciado 1"]))
    assert av.resultado_classe(pd.DataFrame(dict(n=[1], classe_humana=[""])), chave, ris).empty


def _cache(pasta, nome, sistema, eventos):
    janelas = [dict(documento_id=nome, indice=i, inicio=0, fim=1, texto=f"texto {nome} {i} software") for i in range(2)]
    (pasta / f"{nome}.json").write_text(json.dumps(dict(janelas=janelas, riscos=[], eventos=eventos, registros=[dict(sistema=sistema)])))


def test_janelas_descartadas_ignora_c0_e_identifica_idioma(tmp_path):
    fora = [dict(ponto="G2", regra="janela_fora_de_escopo", acao="descartou", detalhe="janela 1", contagem=1)]
    _cache(tmp_path, "a", "You extract software risks", fora)
    _cache(tmp_path, "b", "Você extrai riscos", fora)
    _cache(tmp_path, "c", "You extract\n\nAlso classify each risk", fora)
    t = av.janelas_descartadas(tmp_path)
    assert sorted(zip(t.documento, t.idioma, t.janela)) == [("a", "en", 1), ("b", "pt", 1)]


def _janelas():
    return pd.DataFrame([dict(idioma=i, documento=f"d{i}{k}", janela=0, texto=("software " if k % 2 else "hardware ") + str(k)) for i in ("en", "pt") for k in range(20)])


def test_amostra_de_janelas_tem_os_estratos_e_e_cega():
    p, k = av.amostra_janelas(_janelas())
    assert len(p) == 20 and (k.groupby(["idioma", "estrato"]).size() == 5).all() and list(p.columns) == av.COLUNAS_JANELAS


def test_amostra_nao_repete_a_mesma_janela_nos_dois_idiomas():
    j = pd.concat([_janelas().query("idioma == 'en'"), _janelas().query("idioma == 'en'").assign(idioma="pt")])
    _, k = av.amostra_janelas(j)
    assert not k.duplicated(["documento", "janela"]).any()


def test_resultado_de_janelas_por_estrato():
    chave = pd.DataFrame(dict(n=[1, 2], idioma="en", documento="d", janela=0, estrato="cita_software"))
    t = av.resultado_janelas(pd.DataFrame(dict(n=[1, 2], trata_de_desenvolvimento_de_software=["s", "N"])), chave).iloc[0]
    assert t.tratavam_de_software == 1 and t.fracao == .5


def test_estabilidade_compara_com_a_base():
    linhas = pd.DataFrame([dict(idioma="en", variante="base", documento="d1", riscos=1, janelas=2, fora=[1], trechos=["requirements kept changing late"]),
                           dict(idioma="en", variante="base", documento="d2", riscos=0, janelas=1, fora=[0], trechos=[]),
                           dict(idioma="en", variante="t03_s1", documento="d1", riscos=1, janelas=2, fora=[1], trechos=["requirements kept changing late"]),
                           dict(idioma="en", variante="t03_s1", documento="d2", riscos=2, janelas=1, fora=[], trechos=["a b c d", "e f g h"])])
    t = av.estabilidade(linhas).iloc[0]
    assert t.acordo_tem_risco == .5 and t.so_na_variante == 1 and t.so_na_base == 0 and t.acordo_janelas == 2 / 3 and t.jaccard_trechos_medio == .5
