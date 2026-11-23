# Demonstração do experimento (abrir no VSCode)

Avaliação offline, em ambiente controlado, na própria máquina (RTX 3050 6 GB). Nada aqui precisa de GPU para **abrir**; rodar de novo é outra história (§5).
Ordem da história: o experimento começou no **notebook** (comparação de modelos, 19/10) e depois foi para o **código** (pipeline e testes, 02–03/11).

## 1. Notebook de comparação de modelos

- Caminho: `/home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/comparacao_modelos.ipynb`
- Última edição: **19/10/2026 17:47** (saídas salvas dessa rodada; modo preliminar)
- 53 células, kernel **Python 3.14.8** (`/usr/bin/python3`, fora do `.venv` do repositório)
- O que mede: F1-macro de **classe** e de **elemento** (13), IC 95% por bootstrap, McNemar exato, κ de Cohen entre modelos, α de Krippendorff, curva da prata, calibração/ECE, quadro comparativo e limitações.
- Alvo: **Garcia** (230 itens, rótulo humano) + **prata** (voto de LLMs, não é gabarito). Modo preliminar não escolhe modelo.

| Grupo | Modelos que aparecem nas células |
|---|---|
| 1. Piso | Trivial (classe majoritária); Zero-shot (âncoras do TBQ) |
| 2. Lexical | TF-IDF + SVM linear; TF-IDF + LogReg; TF-IDF + Naive Bayes |
| 3. Congelado | Serafim-335m + LogReg; + SVM linear; + kNN (k=7); + Random Forest |
| 4. Ajustado | SetFit (serafim-100m); BERTimbau (fine-tuned) |
| 5. Combinado | Ensemble (TF-IDF + Serafim) |
| 6. LLM aberto | Qwen3-8B few-shot (`qwen3:8b`, Ollama) |
| 7. Decisão | Qwen3-8B logits (restrita e calibrada); laya-multilingual (0,3B); JEV-9B (4 bits) |
| Não avaliados | Gemma-3-Gaia-4B (não instalado); kev-0.8b (exige servidor + `typesafe_sdk`) |

São **17 modelos** no quadro final (`quadro_comparativo.md`), de 29 candidatos na seleção. No quadro do notebook, o F1 de classe vai de 0,161 (trivial) a 0,705 (SetFit); o e5 entra depois, no código da seleção (0,719 no Garcia).

Arquivos que o notebook usa e gera, na mesma pasta: `comparacao_lib.py`, `comparacao_llm.py`, `comparacao_decisao.py`, `ESPECIFICACAO-NOTEBOOK-COMPARACAO.md`; saídas `resultados_comparacao.csv`, `quadro_comparativo.{csv,md}`, `figuras_comparacao/`, `comparacao_ambiente.json`.

No VSCode:

```bash
code -r /home/kleyton/Obsidian/Kleyton/40-TCC/experimentos/comparacao_modelos.ipynb
```

Depois escolha o kernel **Python 3.14** (`/usr/bin/python3`) no canto superior direito. Sem esse kernel, as células abrem, mas não rodam.

## 2. Código que roda os testes e a avaliação

**Atenção ao nome:** o grafo é **LangGraph**, não LangChain. O `langchain` saiu das dependências (`pyproject.toml`) e `tests/test_ambiente.py` falha se ele estiver instalado. O cliente do LLM é `ollama`.

| Arquivo | O que faz | GPU |
|---|---|---|
| `src/tcc_pipeline/execucao.py` | monta e roda o grafo dos 3 nós: G1 → Extrator → G2 → Analista → G3 → Consolidador → G4 | — |
| `scripts/rodar_avaliacao.py` | avalia C0, C1 e C2 nos 148 relatórios limpos, em inglês e português; grava 1 linha por documento e 1 por risco | sim |
| `scripts/rodar_estabilidade.py` | 30 relatórios, temperatura 0,3, duas seeds, contra a rodada-base | sim |
| `scripts/analisar_avaliacao.py` | gera as tabelas em `avaliacao/tabelas/` e as planilhas de auditoria (só na primeira vez) | não |
| `scripts/gerar_notebook.py` | gera **e executa** `notebooks/avaliacao.ipynb` a partir das tabelas | não |
| `scripts/testes_llm.py` | testa LLMs do Ollama em duas tarefas: classificação (F1, IC, κ, ECE) e extração (conta riscos e falhas); grafo LangGraph `carregar → próximo → classificar/extrair → medir → relatório` | sim |
| `scripts/rodar_injecao.py` | 120 ataques de prompt em 10 relatórios do piloto | sim |
| `scripts/rodar_v2.py` | teste pequeno dos prompts da V2 | sim |
| `scripts/avaliar_voto.py` | T6, compara o voto dos LLMs com o rótulo humano; **recusa rodar** sem o gabarito | não |

Ordem usada no dia 03/11 (`scripts/encadear_pos_avaliacao.sh`):

```bash
uv run --no-sync python scripts/rodar_avaliacao.py
uv run --no-sync python scripts/analisar_avaliacao.py
uv run --no-sync python -u scripts/rodar_estabilidade.py
uv run --no-sync python scripts/analisar_avaliacao.py
uv run --no-sync python scripts/gerar_notebook.py
```

`scripts/testes_llm.py` roda sozinho, por exemplo:

```bash
uv run --no-sync python scripts/testes_llm.py classificacao --modelos qwen3:8b --amostra 30
```

Onde grava: `~/Obsidian/Kleyton/40-TCC/experimentos/pipeline/avaliacao/` (tabelas, `riscos/*.jsonl`, `documentos/*.csv`, figuras, `meta.json`, logs), `pipeline/testes_llm/<data>/` (com `RELATORIO.md`) e `pipeline/v2/`.

Modelos **no código**: motores do analista `e5_logreg`, `serafim335_logreg` (só português), `tfidf_svm` e `qwen3_dinamico`; extrator `qwen3:8b`. O `testes_llm.py` recebe os modelos por `--modelos`; a rodada salva usou `qwen3:8b` e `llama3.1:8b`.

No VSCode:

```bash
code -r /home/kleyton/projetos/tcc-multiagentes
```

Selecione o interpretador `.venv` (Python 3.12) para o código e para `notebooks/avaliacao.ipynb`.

## 3. Notebook × código: o que reproduz o quê

| | Notebook de comparação (19/10) | Código (02–03/11) |
|---|---|---|
| Pergunta | qual modelo classifica melhor texto curto | como a pipeline se comporta em relatório longo |
| Dados | Garcia (230, humano) + prata (voto de LLM) | 148 relatórios limpos, 294 janelas, 2 idiomas |
| Modelos | 17 (clássicos, encoders, LLMs) | 4 motores + `qwen3:8b` no extrator |
| Métrica principal | F1-macro com IC, κ, McNemar | riscos, JSON inválido, trechos não achados, % em revisão, κ |

- **Não se reproduzem.** São medidas diferentes, em dados diferentes, com meses diferentes.
- Único modelo presente nos dois: **Qwen3-8B**. No notebook, few-shot/logits com F1 0,612 no Garcia+prata; no código, estratégia dinâmica com F1 0,698 em 30 itens do desenvolvimento. Amostras diferentes: não compare os dois números.
- Encoders compartilhados: `multilingual-e5-base` (inglês) e Serafim-335m (português), usados nos vizinhos dos dois lados.
- Quem **reproduz as tabelas do código sem GPU** é `notebooks/avaliacao.ipynb` (03/11), gerado por `scripts/gerar_notebook.py`. O notebook de comparação não faz isso.

## 4. Roteiro de 3 minutos na tela

1. Este arquivo.
2. `comparacao_modelos.ipynb`: célula 4 (dados e quase-duplicatas), 39 (κ entre modelos), 48 (quadro comparativo).
3. `pipeline/testes_llm/20261103-091503-classificacao/RELATORIO.md` (teste dos LLMs, 30 itens).
4. `pipeline/avaliacao/RESULTADOS-AVALIACAO.md` (extração, motores, guardrails, estabilidade, injeção).

## 5. Antes de rodar de novo

- GPU de 6 GB, uma coisa por vez. `rodar_avaliacao.py` leva cerca de 3 h; `testes_llm.py` na classificação leva ~30 min por combinação de modelo e estratégia nos 588 itens.
- As respostas ficam em cache: se parar, rodar de novo continua de onde estava.
- Os 100 itens do teste neutro e o cofre continuam bloqueados. Rótulo de LLM não é gabarito.
- Sem a palavra "simulado": a avaliação é offline, em ambiente controlado, na própria máquina.

## 6. O que não foi verificado

- Nada foi reexecutado para montar esta demonstração; todos os números vêm das saídas salvas (19/10 e 03/11).
- Não conferi se o notebook de comparação ainda roda hoje: ele usa Python 3.14 fora do `.venv` e depende de `laya`, `peft` e `bitsandbytes` instalados no usuário.
- O `testes_llm.py` foi conferido com 30 itens; a rodada completa não foi feita.
