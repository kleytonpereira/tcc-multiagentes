#!/usr/bin/env bash
# Depois das outras cadeias: passa um DOCX e um PDF reais pela pipeline inteira, para fechar a E12.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
LOG=/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/pipeline/avaliacao/encadeamento.log
while pgrep -f '[e]ncadear_(pos_avaliacao|guardrails)' >/dev/null; do sleep 60; done
for a in llis_1489.docx sei_paginas.pdf; do
    echo "=== arquivo real $a $(date +%H:%M)" >> "$LOG"
    if ! uv run --no-sync tcc-pipeline --arquivo "execucoes/testes_reais/$a" --idioma en >> "$LOG" 2>&1; then
        echo "=== FALHOU: arquivo real $a" >> "$LOG"
    fi
done
echo "=== tudo FIM $(date +%H:%M)" >> "$LOG"
