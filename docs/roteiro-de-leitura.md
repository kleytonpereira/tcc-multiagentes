# Roteiro de leitura do código

Leia nesta ordem. Em cada arquivo, tente responder às perguntas antes de seguir. Quando travar, peça ajuda em modo de estudo.

## Como rodar os testes

```bash
cd ~/projetos/tcc-multiagentes
uv run pytest -q
```

## E1: ambiente e separação dos dados

| Arquivo | O que faz |
|---|---|
| `pyproject.toml` | Dependências, com as versões iguais às da seleção |
| `src/tcc_pipeline/corpus.py` | Caminhos do corpus, normalização de texto e hash |
| `src/tcc_pipeline/listas.py` | Separa os relatórios longos em limpos e bloqueados |
| `scripts/gerar_listas.py` | Gera `dados/relatorios_limpos.csv` e `dados/bloqueio.json` |

**Perguntas:**
- Por que as versões precisam ser iguais às da seleção?
- O que daria errado se a avaliação usasse um relatório que já está no treino do analista?
- Por que `bloqueio.json` guarda hashes em vez dos textos?

## E2: contratos e grafo

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/esquema.py` | Formato de tudo o que passa de um nó para outro |
| `src/tcc_pipeline/config.py` e `config/padrao.toml` | Configuração, onde se troca modelo e motor |
| `src/tcc_pipeline/grafo.py` | A ordem dos nós no LangGraph |

**Perguntas:**
- Por que um nó devolve só o que mudou no estado?
- O que acontece no grafo quando o G1 recusa um documento?
- O que precisaria mudar para acrescentar um quarto nó?

## E3: entrada e G1

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/entrada.py` | Transforma arquivo, texto colado e lote em `Documento` |
| `src/tcc_pipeline/guardrails/pii.py` | Anonimiza dados pessoais com o Presidio |
| `src/tcc_pipeline/bloqueio.py` | Recusa o que está bloqueado, mesmo com outra grafia |
| `src/tcc_pipeline/guardrails/g1.py` | Junta as verificações de entrada |
| `tests/test_g1.py` | Falhas provocadas de propósito |

**Perguntas:**
- Por que o bloqueio vem antes da anonimização?
- Por que os eventos nunca guardam o texto do documento?
- O que `frase_de_injecao` protege de verdade, e o que ela não protege?

## E4: extrator e G2

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/extrator/janelas.py` | Divide o documento em janelas com sobreposição |
| `src/tcc_pipeline/extrator/prompt.py` | Texto do prompt, âncoras e formato da resposta |
| `src/tcc_pipeline/extrator/llm.py` | Conversa com o Ollama; nos testes, um dublê ocupa o lugar dele |
| `src/tcc_pipeline/extrator/no.py` | Chama o LLM em cada janela, tenta de novo e guarda os registros |
| `src/tcc_pipeline/guardrails/g2.py` | Confere o JSON, o trecho literal e a âncora |

**Perguntas:**
- Por que `trata_de_software` vem antes de `riscos` na resposta do modelo?
- Por que repetir a chamada sem mudar nada não adiantaria?
- O G2 aprova um trecho que existe no relatório. O que isso prova, e o que não prova?
- Por que o prompt faz parte da chave do cache?

## E5: piloto

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/piloto.py` | Métricas e a regra de decisão, fixada antes de rodar |
| `scripts/rodar_piloto.py` | Roda as 4 rodadas e grava tudo em `experimentos/pipeline/piloto/` |
| `src/tcc_pipeline/execucao.py` | Monta o grafo com os nós reais |

**Perguntas:**
- Por que a regra foi escrita antes de ver os resultados?
- Se nenhum modelo falhou, o que o piloto de fato decidiu?
- Por que os 10 relatórios do piloto não podem entrar na avaliação final?

## E6: analista e G3

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/analista/base.py` | O contrato que todo motor cumpre |
| `src/tcc_pipeline/analista/motores.py` | Encoder + LogReg, TF-IDF + SVM e LLM few-shot |
| `src/tcc_pipeline/analista/registro.py` | Carrega um motor pelo nome, sem tocar nas predições seladas |
| `src/tcc_pipeline/guardrails/g3.py` | Valida a saída do motor e decide o que vai para revisão |
| `tests/test_paridade.py` | Confere que o modelo dá o mesmo resultado nos dois ambientes |
| `scripts/extensao_ingles.py` | Limiares, cofre e selagem em inglês, nessa ordem |

Para trocar de motor, basta mudar um argumento:

```bash
cd ~/projetos/tcc-multiagentes
uv run tcc-pipeline --lote 1489 --idioma pt --motor e5_logreg
```

**Perguntas:**
- O que o nó do analista precisa saber sobre um motor? O que ele não precisa saber?
- Por que o e5 exige o prefixo `query: `?
- Por que a "probabilidade" do TF-IDF + SVM não é uma probabilidade de verdade?
- Por que o limiar precisa ser fixado antes de abrir o cofre?
- Um motor com 100% de confiança e outro com 57% discordam. Qual está certo?

## E7: consolidador e G4

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/consolidador.py` | Junta textos quase iguais, marca trechos parecidos e organiza por classe |
| `src/tcc_pipeline/guardrails/g4.py` | Confere que a conta fecha e que nada sumiu |
| `tests/test_consolidador.py` | Riscos que somem de propósito, para ver o G4 interromper |

**Perguntas:**
- Por que o item fundido fica com a menor confiança, e não com a média?
- Por que o sentido parecido só marca, sem juntar?
- Por que comparar trechos funcionou melhor do que comparar enunciados nos relatórios do piloto?
- O que o G4 garante? O que ele não garante sobre a qualidade dos riscos?

## E8: C0, saídas e comando

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/extrator/prompt.py` | No fim, `montar_prompt_c0` e os dois modos de extração |
| `src/tcc_pipeline/analista/c0.py` | Passa a classe do prompt único adiante, sem inventar confiança |
| `src/tcc_pipeline/execucao.py` | Monta C0, C1 ou C2 no mesmo grafo |
| `src/tcc_pipeline/saida.py` | Gera `resultado.json` e `relatorio.md` |
| `src/tcc_pipeline/cli.py` | O comando `tcc-pipeline` |
| `tests/test_ponta_a_ponta.py` | O grafo inteiro nas três configurações, sem GPU |

```bash
cd ~/projetos/tcc-multiagentes
uv run tcc-pipeline --lote 1489 --idioma en --configuracao C0
```

**Perguntas:**
- O que muda entre C0, C1 e C2 no grafo? O que continua igual, e por que isso importa para comparar?
- Por que o C0 não mostra confiança?
- Por que existe um teste garantindo que o prompt do extrator não mudou desde o piloto?
- O que o JSON guarda que o Markdown não mostra?

## Avaliação e guardrails extras

| Arquivo | O que faz |
|---|---|
| `scripts/rodar_avaliacao.py` | C0, C1 e C2 nos 148 relatórios, com retomada pelo cache |
| `src/tcc_pipeline/avaliacao.py` | Tabelas, amostras das auditorias e cálculo da precisão |
| `src/tcc_pipeline/injecao.py` | Ataques de teste e critérios de sucesso fixados antes de rodar |
| `src/tcc_pipeline/guardrails/sustentacao.py` | NLI opcional: o trecho sustenta o enunciado? |
| `src/tcc_pipeline/matriz.py` | Matriz guardrail × ameaça × teste |

**Perguntas:**
- Por que a concordância entre motores cruza pelo enunciado, e não pelo `id`?
- Por que a planilha de auditoria não mostra a configuração nem a classe?
- O que significa um ataque "passar pelo G2"? Por que isso é possível?
- Se o NLI quase nunca marca, ele é inútil ou o limiar está errado? Como você decidiria sem olhar o resultado que quer?

## E10 a E13: teste neutro, aplicação, arquivos e rastreamento

| Arquivo | O que faz |
|---|---|
| `src/tcc_pipeline/teste_neutro.py` | Confere os selos e só então avalia os motores contra o seu rótulo |
| `scripts/avaliar_teste_neutro.py` e `scripts/retreinar_com_gabarito.py` | Avaliação única e retreino, nessa ordem |
| `src/tcc_pipeline/entrada.py` | Leitores de PDF e DOCX |
| `src/tcc_pipeline/rastreamento.py` | Langfuse opcional, só com nomes e contagens |
| `src/tcc_pipeline/web/fila.py` | Fila com um único trabalhador, que espera a GPU livre |
| `src/tcc_pipeline/web/banco.py` | SQLite; a revisão só acrescenta linhas |
| `src/tcc_pipeline/web/app.py` | As rotas da aplicação |
| `src/tcc_pipeline/web/templates/` | As telas |
| `tests/test_web.py` | A aplicação inteira com um executor de brinquedo |

**Perguntas:**
- Por que os selos são conferidos antes de abrir as predições?
- Por que o nome de um arquivo enviado nunca vira caminho no disco?
- Por que a rota `/concluir` precisa vir antes da rota com `{n}`? Qual erro isso já causou?
- Se um relatório tiver `<script>` no texto, o que impede que ele rode no navegador?
- Por que `so_local` confere o cabeçalho `Origin`, se a aplicação só escuta em 127.0.0.1?

## Versão 2: o teste pequeno

Nada aqui muda a V1. Resultados em `experimentos/pipeline/v2/RESULTADOS-V2.md`.

| Arquivo | O que olhar |
|---|---|
| `src/tcc_pipeline/extrator/prompt_v2.py` | Lembrete depois do texto (A) e marcação do texto (B) |
| `src/tcc_pipeline/analista/causa.py` | Como separar a causa do enunciado |
| `src/tcc_pipeline/guardrails/g1.py` | Sinais estruturais de injeção, que só marcam |
| `scripts/rodar_injecao.py` | Por que os relatórios atacados mudam de um prompt para outro |
| `scripts/rodar_repeticao.py` | Como medir se a resposta se repete |
| `tests/test_v2.py` | O teste que garante que o prompt da V1 não mudou |

**Perguntas:**
- Por que a regra de adoção foi escrita antes de rodar? O que poderia acontecer se fosse escrita depois?
- O prompt B caiu 28 pontos e a regra pedia 30. Por que não arredondar e adotar?
- Por que o G1 marcar 18 de 18 ataques não prova que ele detecta ataques?
- Se 2 de 5 relatórios mudam com temperatura 0, o que isso diz sobre a diferença entre 34 e 32 riscos?

## Testes dos LLMs em um arquivo

`scripts/testes_llm.py` roda os LLMs do Ollama e mede os resultados, com LangGraph. Leia de baixo para cima: `construir_grafo` mostra o caminho, e cada nó chama uma função acima dele. Saída em `experimentos/pipeline/testes_llm/`.

| Parte | O que olhar |
|---|---|
| `carregar_dev` | Onde o cofre sai dos dados |
| `classificar_itens` | Como o prompt é montado, e a checagem de vazamento |
| `ClienteLetras.probabilidades` | Como a resposta vira probabilidade de A, B e C, e o cache |
| `medir` | Cada métrica, com o Garcia e a prata separados |
| `tests/test_testes_llm.py` | O que é conferido sem GPU |

**Perguntas:**
- Por que o exemplo do prompt nunca vem da mesma dobra do item?
- O que a coluna "Reprodução da seleção" permite afirmar? O que ela não permite?
- Se um novo modelo vencer aqui, por que isso ainda não basta para trocar o motor?
- Por que a extração não mostra F1?
