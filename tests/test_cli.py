from tcc_pipeline import cli


def test_formato_nao_suportado_sai_com_erro_claro(tmp_path, capsys):
    p = tmp_path / "a.xlsx"
    p.write_bytes(b"x")
    assert cli.main(["--arquivo", str(p)]) == 2
    assert "não suportado" in capsys.readouterr().err


def test_arquivo_inexistente_sai_com_erro_claro(tmp_path, capsys):
    assert cli.main(["--arquivo", str(tmp_path / "nao_existe.txt")]) == 2
    assert "Entrada invalida" in capsys.readouterr().err


def test_lote_inexistente_sai_com_erro_claro(capsys):
    assert cli.main(["--lote", "999999999"]) == 2
    assert "Entrada invalida" in capsys.readouterr().err


def test_motor_de_outro_idioma_sai_com_erro_claro(capsys):
    assert cli.main(["--texto", "x", "--idioma", "en", "--motor", "serafim335_logreg"]) == 2
    assert "Configuracao invalida" in capsys.readouterr().err
