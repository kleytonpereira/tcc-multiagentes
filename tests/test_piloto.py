from tcc_pipeline.piloto import Rodada, decidir


def _r(modelo="qwen3:8b", ancoras=True, **kw):
    base = dict(documentos=10, janelas=100, brutos=100, segundos=100.0)
    return Rodada(modelo=modelo, ancoras=ancoras, **(base | kw))


def _d(r8=None, r4=None, sem=None):
    return decidir(r8 or _r(), r4 or _r("qwen3:4b"), sem or _r(ancoras=False))


def test_sem_problema_fica_o_8b_com_ancoras():
    assert _d() == dict(modelo="qwen3:8b", motivos_troca=[], usar_ancoras=True)


def test_erro_de_memoria_troca_o_modelo():
    assert _d(r8=_r(erro="ResponseError: out of memory"))["motivos_troca"] == ["memoria"]


def test_modelo_parte_na_cpu_nao_conta_como_estouro_de_memoria():
    assert _d(r8=_r(menor_fracao_vram=0.9))["modelo"] == "qwen3:8b"


def test_tempo_projetado_acima_de_48_horas_troca_o_modelo():
    # 300 s por relatorio x 148 x 4 passadas = 49,3 h
    assert _d(r8=_r(segundos=3000.0))["motivos_troca"] == ["tempo"]
    assert _d(r8=_r(segundos=2900.0))["motivos_troca"] == []


def test_falhas_dez_pontos_acima_do_4b_trocam_o_modelo():
    assert _d(r8=_r(janelas_json_invalido=10))["motivos_troca"] == ["falhas"]
    assert _d(r8=_r(janelas_json_invalido=9))["motivos_troca"] == []


def test_falhas_do_4b_nao_contam_se_ele_deu_erro():
    assert _d(r8=_r(janelas_json_invalido=50), r4=_r("qwen3:4b", erro="x"))["motivos_troca"] == []


def test_ancoras_saem_so_com_dez_pontos_a_mais_de_trechos_nao_encontrados():
    assert not _d(r8=_r(trechos_nao_encontrados=10))["usar_ancoras"]
    assert _d(r8=_r(trechos_nao_encontrados=9))["usar_ancoras"]


def test_sem_brutos_nao_divide_por_zero():
    assert _r(brutos=0).taxa_trecho == 0
