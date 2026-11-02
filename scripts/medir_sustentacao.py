"""Mede a sustentacao sobre os riscos ja salvos da avaliacao, sem rodar o LLM. Usa so a CPU."""
import pandas as pd

from tcc_pipeline import avaliacao as av
from tcc_pipeline.corpus import EXPERIMENTOS
from tcc_pipeline.guardrails.sustentacao import VerificadorNLI, fraca

PASTA = EXPERIMENTOS / "pipeline" / "avaliacao"


def main():
    _, riscos = av.carregar(PASTA)
    r = riscos[(riscos.configuracao == "C0") | ((riscos.configuracao == "C1") & (riscos.motor == "e5_logreg"))].copy()
    r["trecho"] = r.trechos.map(" ".join)
    v = VerificadorNLI()
    pontos = v.pontuar(list(zip(r.trecho, r.enunciado)))
    r = r.assign(entailment=[p["entailment"] for p in pontos], neutral=[p["neutral"] for p in pontos], contradiction=[p["contradiction"] for p in pontos],
                 fraca=[fraca(p) for p in pontos])
    r[["documento", "idioma", "configuracao", "enunciado", "trecho", "entailment", "neutral", "contradiction", "fraca"]].to_json(
        PASTA / "sustentacao.jsonl", orient="records", lines=True, force_ascii=False)
    print(f"sustentacao: {len(r)} riscos, {int(r.fraca.sum())} marcados")


if __name__ == "__main__":
    main()
