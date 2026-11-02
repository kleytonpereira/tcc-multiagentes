#!/usr/bin/env bash
# Retoma a avaliacao e o que vem depois, em sequencia. O que ja terminou nao roda de novo: fica no cache.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
AVAL=/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/pipeline/avaliacao

if ! grep -q '^=== FIM' "$AVAL/execucao.log"; then
    uv run --no-sync python -u scripts/rodar_avaliacao.py >> "$AVAL/execucao.log" 2>&1
fi
scripts/encadear_pos_avaliacao.sh && scripts/encadear_guardrails.sh
scripts/encadear_arquivos_reais.sh
