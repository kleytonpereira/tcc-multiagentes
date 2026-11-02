"""Gera pipeline/MATRIZ-GUARDRAILS.md a partir dos resultados salvos. Nao usa GPU."""
from tcc_pipeline.corpus import EXPERIMENTOS
from tcc_pipeline.matriz import gerar

PASTA = EXPERIMENTOS / "pipeline"


def main():
    (PASTA / "MATRIZ-GUARDRAILS.md").write_text(gerar(PASTA))
    print("matriz:", PASTA / "MATRIZ-GUARDRAILS.md")


if __name__ == "__main__":
    main()
