"""Rastreamento opcional no Langfuse local, por no do grafo. So envia nomes e contagens, nunca texto de documento.

Sem chaves no ambiente, sem o pacote ou com o servidor fora do ar, a pipeline roda igual: uma falha aqui nunca derruba a execucao.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .corpus import RAIZ

HOST_PADRAO = "http://127.0.0.1:3000"


def carregar_env(arquivo: Path = RAIZ / ".env") -> None:
    """Le chave=valor do .env do projeto, fora do git, sem sobrescrever o ambiente."""
    if arquivo.exists():
        for linha in arquivo.read_text().splitlines():
            if "=" in linha and not linha.lstrip().startswith("#"):
                k, v = linha.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def resumo_seguro(saida: dict) -> dict:
    """So o que se pode enviar: quantidades e nomes de regra."""
    r = {k: len(saida[k]) for k in ("janelas", "riscos_brutos", "riscos_extraidos", "riscos_analisados", "riscos_finais", "registros_llm") if k in saida}
    if "eventos" in saida:
        r["eventos"] = dict(Counter(e.regra for e in saida["eventos"]))
    if "recusado" in saida:
        r["recusado"] = saida["recusado"]
    if "contagem" in saida:
        r["contagem"] = saida["contagem"]
    return r


class Rastreador:
    def __init__(self, cliente):
        self.cliente = cliente

    @contextmanager
    def execucao(self, metadados: dict):
        with self.cliente.start_as_current_observation(name="pipeline", as_type="span", metadata=metadados) as span:
            yield span
        self._enviar()

    def _enviar(self):
        try:
            self.cliente.flush()
        except Exception as e:
            print(f"Rastreamento: falha ao enviar ({type(e).__name__})", file=sys.stderr)

    def envolver(self, nome: str, no):
        def rastreado(estado):
            with self.cliente.start_as_current_observation(name=nome, as_type="span") as span:
                saida = no(estado)
                span.update(metadata=resumo_seguro(saida))
            return saida
        return rastreado


def criar_rastreador() -> Rastreador | None:
    carregar_env()
    pub, sec = os.environ.get("LANGFUSE_PUBLIC_KEY"), os.environ.get("LANGFUSE_SECRET_KEY")
    if not (pub and sec):
        return None
    try:
        from langfuse import Langfuse
        c = Langfuse(public_key=pub, secret_key=sec, base_url=os.environ.get("LANGFUSE_HOST", HOST_PADRAO))
        if not c.auth_check():
            raise RuntimeError("chaves recusadas")
    except Exception as e:
        print(f"Rastreamento desligado: {type(e).__name__}", file=sys.stderr)
        return None
    return Rastreador(c)
