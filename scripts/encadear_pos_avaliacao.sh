#!/usr/bin/env bash
# Espera a avaliacao terminar e roda o que depende dela, em ordem. So uma coisa por vez na GPU.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
AVAL=/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/pipeline/avaliacao
LOG="$AVAL/encadeamento.log"

while pgrep -f '[r]odar_avaliacao.py' >/dev/null; do sleep 60; done

if ! grep -q '^=== FIM' "$AVAL/execucao.log"; then
    echo "=== cadeia interrompida: a avaliacao nao terminou $(date +%H:%M)" >> "$LOG"
    exit 1
fi

etapa() {
    echo "=== $1 $(date +%H:%M)" >> "$LOG"
    shift
    if ! "$@" >> "$LOG" 2>&1; then
        echo "=== FALHOU: $* $(date +%H:%M)" >> "$LOG"
        exit 1
    fi
}

etapa "tabelas e auditoria" uv run --no-sync python scripts/analisar_avaliacao.py
etapa "estabilidade" uv run --no-sync python -u scripts/rodar_estabilidade.py
etapa "tabelas com estabilidade" uv run --no-sync python scripts/analisar_avaliacao.py
etapa "notebook" uv run --no-sync python scripts/gerar_notebook.py
echo "=== cadeia FIM $(date +%H:%M)" >> "$LOG"
