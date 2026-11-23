#!/usr/bin/env bash
# Medicoes da V2 em sequencia: primeiro a CPU, depois a GPU, uma coisa por vez. Uma falha nao impede as seguintes.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
LOG=/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/pipeline/v2/execucao.log

etapa() {
    echo "=== $1 $(date +%H:%M)" >> "$LOG"
    shift
    if ! "$@" >> "$LOG" 2>&1; then
        echo "=== FALHOU: $* $(date +%H:%M)" >> "$LOG"
    fi
}

etapa "causa e consenso" env CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/medir_causa_consenso.py
etapa "planilha do presidio" env CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/amostra_presidio.py
etapa "repeticao" uv run --no-sync python -u scripts/rodar_repeticao.py
etapa "utilidade da v2" uv run --no-sync python -u scripts/rodar_v2.py
etapa "injecao v2_a" uv run --no-sync python -u scripts/rodar_injecao.py --modo v2_a --idiomas en --objetivos escopo
etapa "injecao v2_b" uv run --no-sync python -u scripts/rodar_injecao.py --modo v2_b --idiomas en --objetivos escopo
echo "=== v2 tudo FIM $(date +%H:%M)" >> "$LOG"
