# Auditoria humana

Código da auditoria da Seção 4.5 do TCC: um único avaliador julgou às cegas 100 riscos sorteados da saída do sistema completo no caminho em inglês, com o e5 no Analista. Os números estão na Tabela 9 e na Seção 5.3 do texto, e o agregado, em `resultados/auditoria/auditoria.json`.

A planilha julgada e a chave não estão no repositório: a planilha traz os enunciados e os trechos dos relatórios, que não são redistribuídos (ver o README da raiz). Quem tiver as duas coloca os arquivos em `auditoria/`, na pasta dos experimentos, e chega aos mesmos números.

## Passos

1. `sortear.py` sorteia os 100 riscos de `pipeline/avaliacao/riscos/en_C2_e5_logreg.jsonl`, que reúne 582 riscos de 82 relatórios. O sorteio é estratificado por relatório, com cota proporcional ao número de riscos de cada um, e usa as sementes 2026112601 e 2026112602. A chave sai em `auditoria/chave_NAO_ABRIR.csv`.
2. A planilha cega, `auditoria/julgamento_devolvido.xlsx` (aba `julgamento`), mostra em cada linha só o enunciado e o trecho, com a tradução para o português ao lado. Ela não mostra o relatório, a classe dada pelo sistema, a confiança nem a marca de revisão. O avaliador preenche:

| Coluna | O que responder |
|---|---|
| `c1_evento_incerto_com_causa` | S se o item descreve um risco com causa identificável, identificada corretamente a partir do trecho; N se é só efeito ou recomendação, ou se o trecho não sustenta o enunciado. Evento já ocorrido não leva a N. |
| `c2_desenvolvimento_de_software` | S se é risco de desenvolvimento de software. |
| `c3_risco_unico` | S se o item contém um único risco. |
| `classe_humana` | A, B ou C, pela origem do risco, nos itens com causa = S. |
| `observacao` | livre. |

3. `analisar.py` lê a planilha e a chave e grava `auditoria/auditoria.json`, só com números. Depois, `scripts/exportar_resultados.py` copia o arquivo para `resultados/auditoria/`.

## Plano de análise

O plano foi registrado antes do julgamento, e cada ajuste feito depois dele, com a data e o motivo. O desfecho principal é causa = S, em k/100, com intervalo de confiança de 95% de Wilson. Escopo e risco único são dados entre os itens com causa = S, porque um item sem causa já está rejeitado, e o item é aceito com S nos três critérios.

A comparação da classe entrou por um ajuste, decidido antes do julgamento e registrado antes de abrir a classe do sistema: concordância nos itens com causa = S, com Wilson e kappa de Cohen, e, como exploratório, separada por escopo. A classe pede um conhecimento do domínio que o avaliador não tem, e por isso esse número mede a concordância com ele, e não o acerto do Analista.
