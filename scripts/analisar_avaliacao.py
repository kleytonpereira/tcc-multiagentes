"""Gera as tabelas da avaliacao e, uma unica vez, a planilha de auditoria. Nao usa GPU."""
import pandas as pd

from tcc_pipeline import avaliacao as av
from tcc_pipeline.corpus import EXPERIMENTOS

PASTA = EXPERIMENTOS / "pipeline" / "avaliacao"
TABELAS = PASTA / "tabelas"
AUDITORIA = PASTA / "auditoria"


def main():
    docs, riscos = av.carregar(PASTA)
    TABELAS.mkdir(exist_ok=True)
    tabelas = dict(extracao=av.extracao(docs), concentracao=av.concentracao(riscos), motores=av.motores(riscos), concordancia=av.concordancia(riscos),
                   consolidador=av.efeito_consolidador(riscos, docs), cobertura=av.cobertura(riscos), ancora_x_motor=av.ancora_x_motor(riscos))
    for nome, t in tabelas.items():
        t.to_csv(TABELAS / f"{nome}.csv", index=False)
        print(f"\n--- {nome}\n{t.round(3).to_string(index=False)}")
    AUDITORIA.mkdir(exist_ok=True)
    chave = AUDITORIA / "chave_auditoria_NAO_ABRIR.csv"
    if not chave.exists():   # sortear de novo mudaria a amostra depois de o aluno comecar
        planilha, k = av.amostra_auditoria(riscos)
        planilha.to_csv(AUDITORIA / "planilha_auditoria.csv", index=False)
        k.to_csv(chave, index=False)
        print(f"\nauditoria: {len(planilha)} enunciados sorteados; {k.documento.nunique()} relatorios")
    chave_j = AUDITORIA / "chave_janelas_NAO_ABRIR.csv"
    if not chave_j.exists():
        planilha, k = av.amostra_janelas(av.janelas_descartadas(PASTA / "cache_extracao"))
        planilha.to_csv(AUDITORIA / "planilha_janelas.csv", index=False)
        k.to_csv(chave_j, index=False)
        print(f"janelas descartadas: {len(planilha)} sorteadas")
    preenchida = AUDITORIA / "auditoria_preenchida.csv"
    if preenchida.exists():
        p = pd.read_csv(preenchida)
        for nome, t in (("auditoria", av.resultado_auditoria(p, pd.read_csv(chave))), ("auditoria_classe", av.resultado_classe(p, pd.read_csv(chave), riscos))):
            t.to_csv(TABELAS / f"{nome}.csv", index=False)
            print(f"\n--- {nome}\n{t.round(3).to_string(index=False)}")
        arq_sust = PASTA / "sustentacao.jsonl"
        if arq_sust.exists():
            t = av.sustentacao_por_auditoria(pd.read_json(arq_sust, lines=True), p, pd.read_csv(chave))
            t.to_csv(TABELAS / "sustentacao_auditoria.csv", index=False)
            print(f"\n--- sustentacao_auditoria\n{t.round(3).to_string(index=False)}")
    preenchida_j = AUDITORIA / "janelas_preenchida.csv"
    if preenchida_j.exists():
        t = av.resultado_janelas(pd.read_csv(preenchida_j), pd.read_csv(chave_j))
        t.to_csv(TABELAS / "auditoria_janelas.csv", index=False)
        print(f"\n--- auditoria_janelas\n{t.round(3).to_string(index=False)}")
    arq_est = PASTA / "estabilidade" / "resultados.jsonl"
    if arq_est.exists():
        t = av.estabilidade(pd.read_json(arq_est, lines=True))
        t.to_csv(TABELAS / "estabilidade.csv", index=False)
        print(f"\n--- estabilidade\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
