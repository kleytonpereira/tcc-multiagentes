"""Metricas e regra de decisao do piloto, fixadas em ESPECIFICACAO-PIPELINE.md §6 antes de rodar."""
from __future__ import annotations

from dataclasses import asdict, dataclass

LIMITE_HORAS = 48.0
DIFERENCA_PONTOS = 0.10
RELATORIOS_AVALIACAO = 148
PASSADAS = 4   # 2 idiomas x (extrator + C0)


@dataclass
class Rodada:
    modelo: str
    ancoras: bool
    documentos: int = 0
    janelas: int = 0
    janelas_json_invalido: int = 0   # falhou na primeira tentativa
    janelas_perdidas: int = 0        # falhou em todas as tentativas
    janelas_fora_de_escopo: int = 0
    documentos_sem_risco: int = 0
    brutos: int = 0
    aprovados: int = 0
    trechos_nao_encontrados: int = 0
    segundos: float = 0.0
    tokens_entrada_max: int = 0
    menor_fracao_vram: float = 1.0
    erro: str = ""

    @property
    def taxa_json(self) -> float:
        return self.janelas_json_invalido / max(self.janelas, 1)

    @property
    def taxa_trecho(self) -> float:
        return self.trechos_nao_encontrados / max(self.brutos, 1)

    @property
    def falhas(self) -> float:
        return self.taxa_json + self.taxa_trecho

    @property
    def horas_projetadas(self) -> float:
        return self.segundos / max(self.documentos, 1) * RELATORIOS_AVALIACAO * PASSADAS / 3600

    def resumo(self) -> dict:
        return asdict(self) | dict(taxa_json=self.taxa_json, taxa_trecho=self.taxa_trecho, falhas=self.falhas,
                                   horas_projetadas=self.horas_projetadas)


def decidir(r8: Rodada, r4: Rodada, r8_sem: Rodada) -> dict:
    """Modelo: fica o 8b, salvo memoria, tempo ou falhas muito acima do 4b. Ancoras: ficam, salvo mais trechos nao encontrados."""
    motivos = []
    if r8.erro:   # parte do modelo na CPU nao e estouro de memoria: esse custo aparece no tempo
        motivos.append("memoria")
    if r8.horas_projetadas > LIMITE_HORAS:
        motivos.append("tempo")
    if not r4.erro and r8.falhas - r4.falhas >= DIFERENCA_PONTOS:
        motivos.append("falhas")
    usar_ancoras = r8.taxa_trecho - r8_sem.taxa_trecho < DIFERENCA_PONTOS
    return dict(modelo="qwen3:4b" if motivos else "qwen3:8b", motivos_troca=motivos, usar_ancoras=usar_ancoras)
