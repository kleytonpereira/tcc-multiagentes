# Pipeline de riscos de projeto de software

Extrator (LLM local) → analista (motor trocável) → consolidador, com guardrails G1 a G4. Classifica nas 3 classes da taxonomia do SEI (Carr et al., 1993).

## Como usar

Com o Ollama rodando:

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

Para entender o código, siga `docs/roteiro-de-leitura.md`. A especificação está em `40-TCC/experimentos/ESPECIFICACAO-PIPELINE.md`.
