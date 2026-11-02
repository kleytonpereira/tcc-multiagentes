"""Transforma cada tipo de entrada em um `Documento`, para o resto da pipeline nao depender do formato."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from .corpus import carregar_longos, hash_texto, texto_relatorio
from .esquema import Documento



class EntradaNaoSuportada(ValueError):
    pass


def _ler_texto(caminho: Path) -> str:
    return caminho.read_text(encoding="utf-8")


def _ler_pdf(caminho: Path) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError
    try:
        leitor = PdfReader(caminho)
        if leitor.is_encrypted:
            raise EntradaNaoSuportada("PDF protegido por senha não é lido")
        texto = "\n\n".join(p.extract_text() or "" for p in leitor.pages).strip()
    except PyPdfError as e:
        raise EntradaNaoSuportada(f"não foi possível ler o PDF: {e}") from e
    if not texto:
        # imagem digitalizada: sem OCR nesta versao, e melhor recusar do que seguir com texto vazio
        raise EntradaNaoSuportada("PDF sem camada de texto: digitalizado como imagem, e esta versão não faz OCR")
    return texto


def _ler_docx(caminho: Path) -> str:
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError
    from zipfile import BadZipFile
    try:
        d = Document(str(caminho))
    except (PackageNotFoundError, BadZipFile, KeyError, ValueError) as e:
        raise EntradaNaoSuportada(f"não foi possível ler o DOCX: {e}") from e
    partes = [p.text for p in d.paragraphs if p.text.strip()]
    partes += [" | ".join(c.text.strip() for c in linha.cells) for t in d.tables for linha in t.rows]
    return "\n\n".join(partes)


LEITORES = {".txt": _ler_texto, ".md": _ler_texto, ".pdf": _ler_pdf, ".docx": _ler_docx}


def documento_de_texto(texto: str, nome: str | None = None) -> Documento:
    h = hash_texto(texto)
    return Documento(id=f"texto-{h[:12]}", origem="texto", nome=nome, texto=texto, hash=h)


def documento_de_arquivo(caminho: Path, nome: str | None = None) -> Documento:
    caminho = Path(caminho)
    leitor = LEITORES.get(caminho.suffix.lower())
    if leitor is None:
        raise EntradaNaoSuportada(f"formato {caminho.suffix or 'sem extensão'} não suportado")
    try:
        texto = leitor(caminho)
    except UnicodeDecodeError as e:
        raise EntradaNaoSuportada("o arquivo de texto não está em UTF-8") from e
    h = hash_texto(texto)
    return Documento(id=f"arquivo-{h[:12]}", origem="arquivo", nome=nome or caminho.name, texto=texto, hash=h)


def documentos_do_lote(ids: Iterable[int | str]) -> Iterator[Documento]:
    """Relatorios do LLIS pelo id. Quem chama decide quais: normalmente a lista limpa."""
    longos = carregar_longos()
    longos["id"] = longos["id"].astype(str)
    por_id = longos.set_index("id")
    for i in map(str, ids):
        texto = texto_relatorio(por_id.loc[i])
        yield Documento(id=f"llis-{i}", origem="lote", nome=f"LLIS {i}", texto=texto, hash=hash_texto(texto))
