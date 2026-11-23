# Roteiro de demonstração (professor, TCC2)

Abrir o projeto no VSCode: `code /home/kleyton/projetos/tcc-multiagentes`

## 1. Notebook de comparação de modelos

`/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/comparacao_modelos.ipynb`

- 53 células; compara todos os modelos do §6 do CONTEXTO-TCC para classificar
  enunciados de risco em 3 classes e 13 elementos da taxonomia SEI.
- Estrutura por fator isolado (não é ranking): Piso → Lexical → Congelado → Ajustado → Combinado → LLM aberto/decisão.
- Modelos testados (quadro em `quadro_comparativo.md`): Trivial, Zero-shot TBQ,
  TF-IDF+SVM/LogReg/NB, Serafim-335m+LogReg/SVM/kNN/RF, SetFit (serafim-100m),
  BERTimbau fine-tuned, Ensemble TF-IDF+Serafim, Qwen3-8B (few-shot e logits),
  laya-0.3B e JEV-9B (4 bits).
- Raciocínio por trás de cada decisão: `COMO_MONTEI_O_NOTEBOOK.md` (mesma pasta).
- Imports do notebook: `comparacao_lib.py` e `comparacao_llm.py` na mesma pasta
  (`/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/`).

## 2. Código de avaliação (LangGraph, do ecossistema LangChain)

`/home/kleyton/projetos/tcc-multiagentes/scripts/testes_llm.py`

- Orquestra os testes dos LLMs com `StateGraph` (`from langgraph.graph import ...`) e
  avalia o modelo com `f1_score` e `confusion_matrix` (scikit-learn), com McNemar exato.
- Rodar:
  ```
  uv run python scripts/testes_llm.py classificacao --modelos qwen3:8b --amostra 10
  ```
  (`--amostra` para conferir rápido; sem ela roda os 588 itens. Exigem o Ollama com o modelo instalado.)

## Ponto de atenção (dizer com precisão ao professor)

- Não há `import langchain` no código do projeto; a orquestração usa **LangGraph**,
  que é a biblioteca de grafos do ecossistema LangChain (mesma organização, citada
  como langchain2024 na monografia). Se ele pedir "o código LangChain", mostrar o
  `StateGraph` do `testes_llm.py`.
- Resultados da avaliação: `~/Obsidian/Kleyton/40-TCC/experimentos/pipeline/avaliacao/RESULTADOS-AVALIACAO.md`.
