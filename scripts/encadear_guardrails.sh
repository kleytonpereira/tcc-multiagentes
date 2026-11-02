#!/usr/bin/env bash
# Espera a primeira cadeia terminar e roda o teste de injecao (GPU), a sustentacao (CPU), a matriz e o notebook.
cd "$(dirname "$0")/.." || exit 1
AVAL=/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/pipeline/avaliacao
LOG="$AVAL/encadeamento.log"

while pgrep -f '[e]ncadear_pos_avaliacao' >/dev/null; do sleep 60; done

if ! grep -q '^=== cadeia FIM' "$LOG"; then
    echo "=== guardrails nao rodou: a primeira cadeia nao terminou $(date +%H:%M)" >> "$LOG"
    exit 1
fi

etapa() {
    echo "=== $1 $(date +%H:%M)" >> "$LOG"
    shift
    if ! "$@" >> "$LOG" 2>&1; then
        echo "=== FALHOU: $* $(date +%H:%M)" >> "$LOG"
        return 1
    fi
}

# uma falha aqui nao impede as etapas seguintes: elas leem o que existir
etapa "teste de injecao" env HF_HUB_OFFLINE=1 uv run --no-sync python -u scripts/rodar_injecao.py
etapa "sustentacao" env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" uv run --no-sync python scripts/medir_sustentacao.py
etapa "matriz" uv run --no-sync python scripts/gerar_matriz.py
etapa "notebook final" env HF_HUB_OFFLINE=1 uv run --no-sync python scripts/gerar_notebook.py
echo "=== guardrails FIM $(date +%H:%M)" >> "$LOG"
