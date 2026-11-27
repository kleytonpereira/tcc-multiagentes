# Sistema multiagente para identificação de riscos de projetos de software

Código do Trabalho de Conclusão de Curso *Sistema Multiagente para Identificação de Riscos de Projetos de Software* (Engenharia de Software, UFC Quixadá, 2026).

O sistema lê um documento de projeto em texto não estruturado e devolve riscos classificados nas três classes da taxonomia do SEI (Carr et al., 1993), cada um ligado ao trecho literal de onde saiu. Tudo roda na máquina local: o modelo de linguagem é servido pelo Ollama, e nenhum serviço externo é chamado.

Fluxo, orquestrado como grafo de estados no LangGraph:

```
documento → G1 → Extrator (Qwen3-8B) → G2 → Analista (e5 + regressão logística) → G3 → Consolidador → G4 → relatório
```

| Pasta | Conteúdo |
|---|---|
| `src/tcc_pipeline/` | nós, guardrails, prompts, CLI e aplicação web local |
| `tests/` | testes automatizados, incluindo os testes de falha provocada de cada guardrail |
| `scripts/` | avaliação, análise, teste de injeção e geração do notebook |
| `notebooks/resultados_tcc.ipynb` | **os números do TCC, na ordem dos capítulos**: dados, voto, seleção do motor, conjunto de teste, avaliação, guardrails, auditoria humana, piloto e injeção |
| `notebooks/avaliacao.ipynb` | detalhes da avaliação nos 148 relatórios |
| `resultados/` | resultados agregados que os notebooks leem (só números, sem texto dos datasets) |
| `reproducao/` | código que preparou os dados (coleta, voto, tradução), escolheu o motor do Analista e analisou a auditoria humana, com a ordem dos passos |
| `config/padrao.toml` | parâmetros do Extrator, dos guardrails e do Consolidador |

## Reproduzir os resultados

Os notebooks abrem e rodam em qualquer máquina, porque só leem `resultados/`:

```bash
uv sync
uv run jupyter lab notebooks/resultados_tcc.ipynb
```

Quem tiver as fontes chega aos mesmos números assim: coloca os dados em `reproducao/`, roda os passos de `reproducao/README.md`, depois `scripts/exportar_resultados.py`, que reescreve `resultados/`, e `scripts/gerar_notebook_resultados.py`, que reexecuta o notebook.

## Dados que não estão no repositório

O corpus não é redistribuído, por causa das licenças das fontes: a planilha de Garcia, Hauck e Hahn não declara licença, o PERIL e a lista de McConnell são obras protegidas, o questionário do SEI permite reprodução só para uso interno e a ficha do LLIS não traz campo de licença. Pelo mesmo motivo, também ficam de fora os itens traduzidos, os classificadores treinados e os vetores do perfil do G3. A planilha da auditoria humana também fica de fora, porque traz os enunciados e os trechos dos relatórios; os números dela estão em `resultados/auditoria/`.

O código procura esses arquivos na pasta indicada pela variável `TCC_EXPERIMENTOS` (padrão: `experimentos/`, na raiz do repositório; para usar a pasta de reprodução, `TCC_EXPERIMENTOS=$PWD/reproducao`). Sem ela, os testes que não dependem de dados rodam, mas a extração e a avaliação não. Como os dados foram montados está descrito no Capítulo 4 do TCC.

## Como usar

Com o Ollama rodando e os dados no lugar:

```bash
uv sync
uv run tcc-pipeline --arquivo relatorio.txt --idioma en
```

| Opção | Valores | Padrão |
|---|---|---|
| Entrada | `--arquivo` (`.txt`, `.md`, `.pdf`, `.docx`), `--texto` (ou `-` para a entrada padrão), `--lote` | obrigatória |
| `--configuracao` | `C0` prompt único, `C1` extrator + analista, `C2` + consolidador | `C2` |
| `--motor` | `e5_logreg`, `serafim335_logreg` (só `pt`), `tfidf_svm`, `qwen3_dinamico` | `e5_logreg` |
| `--idioma` | `pt`, `en` | `pt` |

Cada execução cria uma pasta em `execucoes/` com `relatorio.md`, para ler, e `resultado.json`, com tudo o que foi enviado e recebido.

Saída `0` é sucesso, `2` é entrada ou configuração inválida, e `3` é documento recusado pelo G1.

## Aplicação web

```bash
uv run tcc-pipeline-web
```

Abra http://127.0.0.1:8765. Ela só escuta na própria máquina e não tem login. As execuções entram em fila, uma por vez, e esperam se um experimento estiver usando a GPU.

## Testes dos LLMs

Roda os modelos do Ollama, mede e escreve `RELATORIO.md` em `experimentos/pipeline/testes_llm/` (pasta de dados, fora do repositório). Usa só o desenvolvimento e o piloto.

```bash
uv run --no-sync python scripts/testes_llm.py classificacao --modelos qwen3:8b llama3.1:8b --estrategias dinamico estatico
```

```bash
uv run --no-sync python scripts/testes_llm.py extracao --modelos qwen3:8b --relatorios 3
```

Na classificação, cada combinação de modelo e estratégia leva cerca de 30 minutos nos 588 itens; use `--amostra 30` para conferir o funcionamento. Na extração, conte cerca de 5 minutos por relatório. As respostas ficam em cache: se a rodada parar, rode de novo.

## Rastreamento opcional

Para ver cada nó no Langfuse local, crie as chaves de um projeto na tela do Langfuse e coloque no arquivo `.env` desta pasta, que fica fora do git:

```text
LANGFUSE_PUBLIC_KEY=sua_chave_publica
LANGFUSE_SECRET_KEY=sua_chave_secreta
LANGFUSE_HOST=http://127.0.0.1:3000
```

Só vão nomes e contagens, nunca texto de documento. Sem as chaves, a pipeline roda igual.

## Testes

```bash
uv run pytest -q
```

Para entender o código, siga `docs/roteiro-de-leitura.md`.
