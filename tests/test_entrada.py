import pandas as pd
import pytest

from tcc_pipeline import corpus
from tcc_pipeline.entrada import EntradaNaoSuportada, documento_de_arquivo, documento_de_texto, documentos_do_lote


@pytest.mark.parametrize("nome", ["a.txt", "b.md"])
def test_arquivo_de_texto_em_utf8(tmp_path, nome):
    p = tmp_path / nome
    p.write_text("Requisitos instáveis", encoding="utf-8")
    d = documento_de_arquivo(p)
    assert d.texto == "Requisitos instáveis" and d.origem == "arquivo" and d.nome == nome


@pytest.mark.parametrize("nome", ["a.xlsx", "sem_extensao"])
def test_formato_nao_suportado(tmp_path, nome):
    p = tmp_path / nome
    p.write_bytes(b"x")
    with pytest.raises(EntradaNaoSuportada, match="não suportado"):
        documento_de_arquivo(p)


@pytest.mark.parametrize("nome,mensagem", [("a.pdf", "ler o PDF"), ("a.docx", "ler o DOCX")])
def test_arquivo_corrompido_da_erro_claro(tmp_path, nome, mensagem):
    p = tmp_path / nome
    p.write_bytes(b"isto nao e um arquivo valido")
    with pytest.raises(EntradaNaoSuportada, match=mensagem):
        documento_de_arquivo(p)


def test_texto_fora_de_utf8_da_erro_claro(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("relatório".encode("latin-1"))
    with pytest.raises(EntradaNaoSuportada, match="UTF-8"):
        documento_de_arquivo(p)


def test_pdf_sem_texto_e_recusado(tmp_path):
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(200, 200)
    p = tmp_path / "imagem.pdf"
    with p.open("wb") as f:
        w.write(f)
    with pytest.raises(EntradaNaoSuportada, match="sem camada de texto"):
        documento_de_arquivo(p)


def test_pdf_com_senha_e_recusado(tmp_path):
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(200, 200)
    w.encrypt("senha")
    p = tmp_path / "senha.pdf"
    with p.open("wb") as f:
        w.write(f)
    with pytest.raises(EntradaNaoSuportada, match="senha"):
        documento_de_arquivo(p)


def test_docx_le_paragrafos_e_tabelas(tmp_path):
    from docx import Document
    d = Document()
    d.add_paragraph("Requisitos mudaram tarde.")
    d.add_paragraph("   ")
    d.add_table(rows=1, cols=2).rows[0].cells[0].text = "celula da tabela"
    p = tmp_path / "r.docx"
    d.save(str(p))
    doc = documento_de_arquivo(p)
    assert "Requisitos mudaram tarde." in doc.texto and "celula da tabela" in doc.texto and doc.nome == "r.docx"


PDF_REAL = corpus.EXPERIMENTOS / "calibracao" / "SEI-93-TR-6_Taxonomy-Based_Risk_Identification.pdf"


@pytest.mark.skipif(not PDF_REAL.exists(), reason="PDF do SEI ausente")
def test_pdf_real_do_sei_vira_texto():
    d = documento_de_arquivo(PDF_REAL)
    assert "Taxonomy" in d.texto and len(d.texto.split()) > 5000


def test_hash_nao_depende_da_grafia():
    assert documento_de_texto("Risco ALTO!").hash == documento_de_texto("risco alto").hash


@pytest.mark.skipif(not corpus.LIMPOS.exists(), reason="rode scripts/gerar_listas.py")
def test_lote_real_monta_texto_sem_campos_nulos():
    i = pd.read_csv(corpus.LIMPOS).id.iloc[0]
    d = next(documentos_do_lote([i]))
    assert d.id == f"llis-{i}" and d.origem == "lote" and d.texto.strip() and "nan" not in d.texto.split("\n\n")
