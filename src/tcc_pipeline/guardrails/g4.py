"""G4: nenhum risco some sem registro. Se a conta nao fechar, a execucao para em vez de gravar um resultado errado."""
from __future__ import annotations

from ..esquema import EstadoPipeline
from .g3 import ErroGuardrail

# So estas regras descartam um risco ja extraido. Janela fora de escopo e JSON invalido nem chegam a gerar risco.
DESCARTES_G2 = {"trecho_nao_encontrado", "enunciado_vazio"}


def g4_verificar(estado: EstadoPipeline) -> dict:
    brutos = len(estado.get("riscos_brutos", []))
    analisados, finais = estado.get("riscos_analisados", []), estado.get("riscos_finais", [])
    descartados = sum(e.contagem for e in estado.get("eventos", []) if e.ponto == "G2" and e.regra in DESCARTES_G2)
    absorvidos = sum(r.fundidos - 1 for r in finais)

    if brutos != descartados + absorvidos + len(finais):
        raise ErroGuardrail(f"a conta nao fecha: {brutos} extraidos, {descartados} descartados, {absorvidos} fundidos, {len(finais)} finais")
    if len(analisados) != absorvidos + len(finais):
        raise ErroGuardrail(f"{len(analisados)} analisados nao batem com {absorvidos} fundidos e {len(finais)} finais")
    if len({r.id for r in finais}) != len(finais):
        raise ErroGuardrail("ids repetidos nos riscos finais")
    faltando = {t for r in analisados for t in r.trechos} - {t for r in finais for t in r.trechos}
    if faltando:
        raise ErroGuardrail(f"{len(faltando)} trechos sumiram na consolidacao")
    for r in finais:
        if not r.trechos or not r.janelas:
            raise ErroGuardrail(f"{r.id} sem origem")
        if r.revisao != bool(r.motivos_revisao):
            raise ErroGuardrail(f"{r.id} com marca de revisao incoerente")
    return dict(extraidos=brutos, descartados=descartados, fundidos=absorvidos, finais=len(finais),
                em_revisao=sum(r.revisao for r in finais))


def no_g4(estado: EstadoPipeline) -> dict:
    return {"contagem": g4_verificar(estado)}
