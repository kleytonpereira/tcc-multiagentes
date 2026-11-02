"""Embeddings iguais aos da selecao: normalizados, com texto cortado em 256 tokens."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

E5 = "intfloat/multilingual-e5-base"
MAX_TOKENS = 256


@lru_cache(maxsize=3)
def _modelo(encoder: str, dispositivo: str):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(encoder, device=dispositivo)
    m.max_seq_length = MAX_TOKENS
    return m


def embeddings(encoder: str, textos: list[str], dispositivo: str = "cpu", lote: int = 16) -> np.ndarray:
    """O e5 foi treinado esperando o prefixo `query: `; sem ele, a saida muda."""
    textos = [("query: " + str(t)) if encoder == E5 else str(t) for t in textos]
    return _modelo(encoder, dispositivo).encode(textos, batch_size=lote, normalize_embeddings=True, show_progress_bar=False)
