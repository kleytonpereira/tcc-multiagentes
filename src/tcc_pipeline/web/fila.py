"""Fila com um unico trabalhador: nunca ha duas execucoes ao mesmo tempo na GPU."""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from ..entrada import documento_de_arquivo, documento_de_texto, documentos_do_lote
from .banco import Banco

# Scripts do experimento que usam a GPU. Com um deles rodando, a aplicacao espera a vez.
PROCESSOS_GPU = "rodar_avaliacao|rodar_estabilidade|rodar_injecao|rodar_piloto|extensao_ingles|extensao_pipeline|selecao_modelos"


def gpu_ocupada() -> bool:
    return subprocess.run(["pgrep", "-f", f"python.*({PROCESSOS_GPU})"], capture_output=True).returncode == 0


def documento_da_execucao(e: dict):
    if e["tipo"] == "lote":
        return next(documentos_do_lote([e["valor"]]))
    if e["tipo"] == "texto":
        return documento_de_texto(Path(e["valor"]).read_text(encoding="utf-8"), e["nome"])
    return documento_de_arquivo(Path(e["valor"]), e["nome"])


class Trabalhador:
    def __init__(self, banco: Banco, executar: Callable, ocupada: Callable[[], bool] = gpu_ocupada, espera_s: float = 2.0):
        self.banco, self.executar, self.ocupada, self.espera_s = banco, executar, ocupada, espera_s
        self._parar = threading.Event()

    def processar_um(self) -> bool:
        """Roda a proxima da fila. Devolve False se nao havia o que rodar ou se a GPU esta ocupada."""
        e = self.banco.proxima()
        if e is None:
            return False
        if self.ocupada():
            self.banco.atualizar(e["id"], no_atual="aguardando_gpu")
            return False
        i = e["id"]
        self.banco.atualizar(i, estado="rodando", no_atual="")
        try:
            doc = documento_da_execucao(e)
            r = self.executar(doc, e["configuracao"], e["motor"], e["idioma"], ao_concluir_no=lambda nome: self.banco.atualizar(i, no_atual=nome))
            c = r.estado.get("contagem") or {}
            self.banco.atualizar(i, estado="recusado" if r.estado.get("recusado") else "concluida", pasta=str(r.pasta), riscos=c.get("finais"), em_revisao=c.get("em_revisao"))
        except Exception as x:   # o erro aparece na tela, e a fila segue para a proxima
            self.banco.atualizar(i, estado="erro", erro=f"{type(x).__name__}: {str(x)[:500]}")
        finally:
            if e["tipo"] in ("arquivo", "texto"):   # o documento enviado nao fica guardado depois de usado
                Path(e["valor"]).unlink(missing_ok=True)
        return True

    def laco(self) -> None:
        while not self._parar.is_set():
            if not self.processar_um():
                time.sleep(self.espera_s)

    def iniciar(self) -> None:
        self.banco.marcar_interrompidas()
        threading.Thread(target=self.laco, daemon=True, name="fila-gpu").start()

    def parar(self) -> None:
        self._parar.set()
