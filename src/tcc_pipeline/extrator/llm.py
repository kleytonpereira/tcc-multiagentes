"""Cliente de LLM. O no extrator depende so de `ClienteLLM`, entao os testes usam um duble."""
from __future__ import annotations

import time
from typing import Protocol

import httpx
from pydantic import BaseModel


class RespostaLLM(BaseModel):
    texto: str
    modelo: str
    digest: str = ""
    opcoes: dict = {}
    duracao_s: float = 0.0
    tokens_entrada: int = 0
    tokens_saida: int = 0
    motivo_fim: str = ""


class ClienteLLM(Protocol):
    def gerar_json(self, sistema: str, usuario: str, esquema: dict, opcoes: dict) -> RespostaLLM: ...

    def descarrega(self) -> None: ...


class TempoEsgotado(RuntimeError):
    """O modelo nao respondeu dentro do tempo maximo."""


class ClienteOllama:
    def __init__(self, modelo: str, tempo_maximo_s: float = 300):
        import ollama
        self.o, self.modelo = ollama.Client(timeout=tempo_maximo_s), modelo
        self.digest = next((m.digest for m in self.o.list().models if m.model == modelo), "")
        if not self.digest:
            raise ValueError(f"modelo {modelo} nao esta instalado no Ollama")

    def gerar_json(self, sistema: str, usuario: str, esquema: dict, opcoes: dict) -> RespostaLLM:
        t0 = time.time()
        try:
            r = self.o.chat(model=self.modelo, messages=[{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
                            format=esquema, think=False, options=opcoes, keep_alive="5m")
        except httpx.TimeoutException as e:
            raise TempoEsgotado(str(e)) from e
        return RespostaLLM(texto=r.message.content or "", modelo=self.modelo, digest=self.digest, opcoes=opcoes,
                           duracao_s=time.time() - t0, tokens_entrada=r.prompt_eval_count or 0,
                           tokens_saida=r.eval_count or 0, motivo_fim=r.done_reason or "")

    def descarrega(self) -> None:
        """Libera a VRAM: uma coisa por vez na GPU."""
        self.o.generate(model=self.modelo, prompt="", keep_alive=0)
