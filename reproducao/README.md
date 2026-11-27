# Reprodução dos experimentos

Esta pasta tem o código que preparou os dados, escolheu o motor do Analista e analisou a auditoria humana. Os dados não vêm junto, por causa das licenças das fontes (ver o README da raiz). Quem tiver as fontes deve colocá-las nas pastas abaixo, ao lado dos scripts, e rodar os passos na ordem. O `.gitignore` impede que qualquer arquivo de dados colocado aqui entre no repositório.

Para o sistema usar esta pasta, aponte a variável de ambiente para ela:

```bash
export TCC_EXPERIMENTOS=$PWD/reproducao
```

## Dados de entrada

Em `datasets-sei/`:

| Arquivo | Fonte |
|---|---|
| `sei_garcia_230.csv` | os 230 riscos de Garcia, Hauck e Hahn, com classe e elemento do SEI (coluna `Risks` com o texto) |
| `peril_uniao_3edicoes.csv` | casos do PERIL (Kendrick) |
| `mcconnell_110_riscos.csv` | lista de riscos de McConnell (*Rapid Development*) |
| `sei_tbq_perguntas.csv`, `sei_tbq_ancoras.csv` e as versões `_pt` | questionário do SEI (Carr et al., 1993): 194 perguntas e 64 perguntas-âncora, uma por atributo |
| `llis_bruto.csv`, `llis_curtos_gp.csv`, `llis_longos_extrator.csv` | gerados por `coleta_llis.py`, a partir da API pública do LLIS |

## Ordem

1. **LLIS:** `python coleta_llis.py`.
2. **Voto de três LLMs** (Seção 4.2 do TCC). O voto foi feito nas interfaces de conversa, sem API: os scripts geram os lotes para colar e registram as respostas.
   - Acurácia do voto contra o rótulo humano: `v3_muitos_exemplos.py gerar`, colar os lotes, `salvar` cada resposta, e `comparar_v3.py`.
   - Corpus: `rotular_corpus.py gerar` e `salvar` para PERIL e McConnell; o mesmo com `--etapa llis` para as lições do LLIS e com `--etapa llis_integral` para as lições longas, votadas com o texto integral. `comparar_llis_integral.py` junta as duas votações do LLIS.
3. **Tradução** (Seção 4.2), em `traducao/`:
   - `preparar.py` sorteia os 100 itens do teste neutro (semente 42) e monta os lotes;
   - as respostas dos três modelos são gravadas com `salvar_traducao.py` e conferidas com `checar.py`;
   - `preparar_integral.py` e `preparar_llis5.py` cobrem as lições longas e os lotes refeitos;
   - `consolidar.py` escolhe cada tradução com o COMET-22 e mede a qualidade com o CometKiwi.
4. **Seleção do motor** (Seção 4.3), em `selecao/`, com os 39 candidatos nas mesmas divisões:
   - `python selecao_modelos.py baratos`, `caros`, `llm`, `decisao` e `escolher`;
   - `python extensao_slm/extensao_slm.py rodar` e `ranking`, para os cinco modelos pequenos de linguagem restantes, nas versões com exemplos fixos e com exemplos parecidos com o item;
   - `python extensao_pipeline.py limiares`, `cofre` e `selar`: limiar de revisão de cada motor, conjunto de teste (usado uma vez) e modelo final;
   - `python extensao_elemento/extensao_elemento.py baratos`, `caros`, `llm`, `decisao` e `ranking`: os mesmos candidatos no elemento, como medida descritiva.
5. **Sistema e avaliação**, na raiz do repositório:
   - `scripts/gerar_listas.py`, `scripts/preparar_perfil.py`, `scripts/rodar_avaliacao.py` e `scripts/analisar_avaliacao.py`;
   - piloto: `scripts/rodar_piloto.py`; teste de injeção: `scripts/rodar_injecao.py`.
6. **Auditoria humana** (Seções 4.5 e 5.3), em `auditoria/`: `sortear.py`, o julgamento da planilha cega e `analisar.py` (ver `auditoria/README.md`).
7. **Resultados:** `scripts/exportar_resultados.py` reescreve `resultados/`, e `scripts/gerar_notebook_resultados.py`, o notebook `notebooks/resultados_tcc.ipynb`.

Os modelos de linguagem locais rodam pelo Ollama. Os passos com modelos grandes precisam de GPU, e o tempo de cada um está no TCC.
