"""Comando da pipeline.

  uv run tcc-pipeline --arquivo relatorio.pdf --idioma en
  uv run tcc-pipeline --lote 1489 --configuracao C0
  cat texto.txt | uv run tcc-pipeline --texto -
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analista.registro import MOTORES
from .entrada import EntradaNaoSuportada, documento_de_arquivo, documento_de_texto, documentos_do_lote
from .execucao import EXECUCOES, executar


def _argumentos(argv):
    ap = argparse.ArgumentParser(prog="tcc-pipeline", description="Extrai e classifica riscos de projeto de software.")
    origem = ap.add_mutually_exclusive_group(required=True)
    origem.add_argument("--arquivo", help="arquivo .txt, .md, .pdf ou .docx")
    origem.add_argument("--texto", help="o texto, ou - para ler da entrada padrao")
    origem.add_argument("--lote", help="id de um relatorio do LLIS")
    ap.add_argument("--configuracao", choices=["C0", "C1", "C2"], default="C2")
    ap.add_argument("--motor", help="padrao: o da configuracao; " + ", ".join(MOTORES["pt"]))
    ap.add_argument("--idioma", choices=["pt", "en"])
    ap.add_argument("--sustentacao", action="store_true", help="liga a verificacao de sustentacao, que so marca para revisao")
    ap.add_argument("--saida", type=Path, default=EXECUCOES, help="pasta das execucoes")
    return ap.parse_args(argv)


def _documento(a):
    if a.arquivo:
        return documento_de_arquivo(Path(a.arquivo))
    if a.texto is not None:
        return documento_de_texto(sys.stdin.read() if a.texto == "-" else a.texto)
    return next(documentos_do_lote([a.lote]))


def main(argv=None) -> int:
    a = _argumentos(argv)
    try:
        doc = _documento(a)
    except (EntradaNaoSuportada, FileNotFoundError, KeyError) as e:
        print(f"Entrada invalida: {e}", file=sys.stderr)
        return 2
    try:
        r = executar(doc, a.configuracao, a.motor, a.idioma, a.saida, a.sustentacao)
    except ValueError as e:
        print(f"Configuracao invalida: {e}", file=sys.stderr)
        return 2
    except ConnectionError:
        print("O Ollama nao esta rodando. Inicie com: ollama serve", file=sys.stderr)
        return 2
    if r.estado.get("recusado"):
        print("Documento recusado:", ", ".join(e.regra for e in r.estado["eventos"] if e.acao == "recusou"), file=sys.stderr)
        print("Relatorio:", r.relatorio)
        return 3
    print(r.estado["contagem"])
    print("Relatorio:", r.relatorio)
    print("Dados:", r.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
