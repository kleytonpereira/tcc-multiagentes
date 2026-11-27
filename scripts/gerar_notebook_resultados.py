"""Gera e executa notebooks/resultados_tcc.ipynb: os números do TCC, na ordem dos capítulos.

O notebook só lê resultados/ (números agregados, sem texto dos datasets), e por isso abre e roda em
qualquer máquina. Quem tiver os dados regenera resultados/ com scripts/exportar_resultados.py.

Uso: uv run --no-sync python scripts/gerar_notebook_resultados.py
"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from tcc_pipeline.corpus import RAIZ

INICIO = '''import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

RES = Path("../resultados")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.precision", 3)
ler_json = lambda caminho: json.loads((RES / caminho).read_text())'''

CELULAS = [
    ("md", """# Resultados do TCC

*Sistema Multiagente para Identificação de Riscos de Projetos de Software* (UFC Quixadá, 2026).

Este notebook mostra os números do texto, na ordem dos capítulos, a partir de `resultados/`. Essa pasta só tem números agregados: o corpus não é redistribuído, por causa das licenças das fontes (ver o README).

**Para reproduzir:** com os dados nas pastas de `reproducao/`, rode os experimentos na ordem do `reproducao/README.md`, depois `scripts/exportar_resultados.py`, que reescreve `resultados/`, e por fim este notebook."""),
    ("code", INICIO),

    ("md", "## 1. Dados (Seção 4.2)\n\nItens de treino por fonte, divisão entre desenvolvimento e conjunto de teste, itens traduzidos e relatórios da avaliação."),
    ("code", '''c = ler_json("dados/contagens.json")
display(pd.Series(c["treino_por_base"], name="itens de treino").to_frame())
print(f"treino: {c['treino_total']} itens; desenvolvimento {c['divisao']['dev']}, conjunto de teste {c['divisao']['teste']}")
print(f"traduzidos: {c['traduzidos_total']} itens, dos quais {c['teste_neutro']} do teste neutro")
print(f"relatórios longos do LLIS: {c['relatorios_longos']}; bloqueados {c['relatorios_bloqueados']}; "
      f"restantes {c['relatorios_restantes']} = piloto {c['relatorios_piloto']} + avaliação {c['relatorios_avaliacao']}")'''),

    ("md", "## 2. Voto de três LLMs (Seções 4.2 e 5.3, Tabela do voto por fonte)\n\nAlfa de Krippendorff na inclusão e na classe (esta, nos itens incluídos). No LLIS, o alfa é o da votação das 2.071 lições; a coluna `entraram` já conta a votação com o texto integral das lições longas."),
    ("code", '''display(pd.read_csv(RES / "voto/acordo_por_fonte.csv"))
a = ler_json("voto/acerto_rotulo_humano.json")
print(f"acerto contra o rótulo humano ({a['itens']} itens): voto {a['voto']:.3f}; "
      f"claude {a['claude']:.3f}, chatgpt {a['chatgpt']:.3f}, gemini {a['gemini']:.3f}")
for k, nome in (("tres_de_acordo", "três de acordo"), ("dois_de_tres", "dois de três")):
    print(f"{nome}: {a[k]['acertos']}/{a[k]['itens']} = {a[k]['acertos'] / a[k]['itens']:.1%}")'''),

    ("md", "## 3. Seleção do motor do Analista (Seções 4.3 e 5.3)\n\nOs 39 candidatos no desenvolvimento (validação cruzada *k-fold*, k = 5). `F1` é o F1-macro nas três classes; `F1_garcia`, nos itens com rótulo humano; `F1_prata`, nos itens rotulados pelo voto. A célula seguinte aplica a regra de quatro passos às colunas do ranking."),
    ("code", '''r = pd.read_csv(RES / "selecao/ranking_desenvolvimento.csv")
display(r[["modelo", "grupo", "custo", "F1", "F1_garcia", "F1_prata", "empata_lider", "passa_trava", "escolhido"]]
        .sort_values("F1", ascending=False).reset_index(drop=True))'''),
    ("code", '''lider = r.loc[r.F1.idxmax()]
empatados = r[r.empata_lider]
restam = empatados[empatados.passa_trava]
menor_custo = restam[restam.custo == restam.custo.min()]
escolhido = menor_custo.loc[menor_custo.F1_garcia.idxmax()]
print(f"1. líder: {lider.modelo} (F1 {lider.F1:.3f})")
print(f"2. empatados com o líder: {len(empatados)}")
print(f"3. saem pela trava humana: {', '.join(empatados[~empatados.passa_trava].modelo)}")
print(f"4. menor custo ({restam.custo.min()}): " + ", ".join(f"{m} ({g:.3f})" for m, g in zip(menor_custo.modelo, menor_custo.F1_garcia)))
print(f"escolhido: {escolhido.modelo}; confere com escolha.json: {ler_json('selecao/escolha.json')['modelo']}")'''),
    ("md", "Os mesmos candidatos, no desenvolvimento, nos itens com rótulo humano e no elemento (13 subcategorias), como nas Figuras dos algoritmos e dos modelos de linguagem."),
    ("code", '''el = pd.read_csv(RES / "selecao/ranking_elemento.csv")[["modelo", "F1"]].rename(columns={"F1": "F1_elemento"})
f = r.merge(el, on="modelo", how="left")
for titulo, grupo in (("Algoritmos de aprendizado de máquina", ~f.grupo.str.startswith("7")), ("Modelos pequenos de linguagem", f.grupo.str.startswith("7"))):
    d = f[grupo].sort_values("F1")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1))
    y = np.arange(len(d))
    for k, (col, cor, nome) in enumerate((("F1", "#6c8ebf", "classe, desenvolvimento"), ("F1_garcia", "#d79b00", "classe, rótulo humano"), ("F1_elemento", "#82b366", "elemento, desenvolvimento"))):
        ax.barh(y + (k - 1) * 0.27, d[col], height=0.27, color=cor, label=nome)
    ax.set_yticks(y, d.modelo, fontsize=8); ax.set_xlim(0, 1); ax.set_xlabel("F1-macro"); ax.set_title(titulo, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right"); fig.tight_layout(); plt.show()'''),

    ("md", "### Conjunto de teste, usado uma única vez\n\nF1 de cada motor nos 147 itens e teste de McNemar contra o escolhido."),
    ("code", '''t = ler_json("selecao/conjunto_de_teste.json")
motores = [m for m in t if m != "mcnemar_contra_escolhido"]
display(pd.DataFrame({m: {"F1 (147)": t[m]["conjunto"]["f1"], "F1 rótulo humano (47)": t[m]["garcia_humano"]["f1"],
                          "F1 voto (100)": t[m]["prata_voto"]["f1"]} for m in motores}).T)
display(pd.DataFrame({m: {"p": v["p"]} for m, v in t["mcnemar_contra_escolhido"].items()}).T)'''),

    ("md", "### Limiar de revisão\n\nFixado no desenvolvimento (menor valor entre 0,4 e 0,9 com acerto de pelo menos 80% e 30 itens acima dele) e conferido no conjunto de teste."),
    ("code", '''lim = ler_json("selecao/limiares.json")["motores"]
linhas = []
for m, v in lim.items():
    curva = {c["limiar"]: c for c in v["curva"]}
    dev = curva.get(v["limiar"])
    teste = t.get(m, {}).get("no_limiar")
    linhas.append(dict(motor=m, limiar=v["limiar"], revisao_desenvolvimento=None if dev is None else 1 - dev["sem_revisao"],
                       revisao_teste=None if not teste else 1 - teste["sem_revisao"]))
display(pd.DataFrame(linhas))'''),

    ("md", "### Inglês e português (Apêndice B.2)\n\nTeste pareado de McNemar nos 588 itens do desenvolvimento."),
    ("code", '''ci = ler_json("selecao/comparacao_idiomas.json")
display(pd.DataFrame({m: {"F1 inglês": v["conjunto"]["f1_en"], "F1 português": v["conjunto"]["f1_pt"], "p": v["conjunto"]["mcnemar"]["p"]} for m, v in ci.items()}).T)'''),

    ("md", "## 4. Avaliação nos 148 relatórios (Seção 5.3)\n\n### As três configurações\n\nC0 é o *prompt* único; C1, sem Consolidador; C2, o sistema completo. Com o e5 como motor do Analista."),
    ("code", '''rc = pd.read_csv(RES / "avaliacao/revisao_por_configuracao.csv")
cfg = rc[rc.motor.isin(["c0", "e5_logreg"])].copy()
cfg["em_revisao_%"] = 100 * cfg.em_revisao / cfg.riscos
display(cfg[["idioma", "configuracao", "riscos", "em_revisao_%"]].pivot(index="configuracao", columns="idioma"))
display(pd.read_csv(RES / "avaliacao/tabelas/consolidador.csv"))
x = ler_json("avaliacao/prompt_unico_x_sistema.json")
print(f"caminho em inglês: {x['fracao_em_comum']:.1%} dos trechos sem Consolidador também aparecem com prompt único; "
      f"nesses, a classe coincide em {x['fracao_mesma_classe']:.1%} ({x['mesma_classe']} de {x['trechos_em_comum']})")'''),
    ("md", "### Extrator\n\nExtração por caminho e configuração, concentração dos riscos e cobertura dos elementos pela âncora."),
    ("code", '''display(pd.read_csv(RES / "avaliacao/tabelas/extracao.csv"))
display(pd.read_csv(RES / "avaliacao/tabelas/concentracao.csv"))
display(pd.read_csv(RES / "avaliacao/tabelas/cobertura.csv"))'''),
    ("md", "### Analista: revisão por motor e concordância entre motores\n\nConfiguração sem Consolidador. Concordância entre motores não diz qual deles está certo."),
    ("code", '''m = pd.read_csv(RES / "avaliacao/tabelas/motores.csv")
d = m[m.motor.isin(["e5_logreg", "tfidf_svm", "qwen3_dinamico"])]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
nomes = ["e5_logreg", "tfidf_svm", "qwen3_dinamico"]; x = np.arange(3)
for k, (idioma, cor) in enumerate((("en", "#6c8ebf"), ("pt", "#d79b00"))):
    v = [100 * float(d[(d.idioma == idioma) & (d.motor == n)].em_revisao.iloc[0]) for n in nomes]
    ax.bar(x + (k - 0.5) * 0.36, v, width=0.36, color=cor, label={"en": "inglês", "pt": "português"}[idioma])
    for xi, vi in zip(x + (k - 0.5) * 0.36, v):
        ax.text(xi, vi + 1.5, f"{vi:.0f}%", ha="center", fontsize=9)
ax.set_xticks(x, ["e5 (motor do sistema)", "TF-IDF com SVM", "Qwen3-8B"]); ax.set_ylabel("riscos em revisão (%)"); ax.set_ylim(0, 112)
ax.legend(frameon=False); fig.tight_layout(); plt.show()
display(pd.read_csv(RES / "avaliacao/tabelas/concordancia.csv"))'''),
    ("md", "### Guardrails\n\nMarcas de revisão por configuração (G3 e G4) e eventos do G1 e do G2 por rodada. A matriz completa, com o teste de falha provocada de cada regra, está em `resultados/avaliacao/matriz_guardrails.md`."),
    ("code", '''display(rc)
ev = []
for arq in sorted((RES / "avaliacao/documentos").glob("*.csv")):
    soma = {}
    for e in pd.read_csv(arq).eventos.dropna():
        for k, v in json.loads(e).items():
            if k.startswith(("G1", "G2")):
                soma[k] = soma.get(k, 0) + v
    ev.append(dict(rodada=arq.stem, **soma))
display(pd.DataFrame(ev).fillna(0).set_index("rodada"))'''),

    ("md", "## 5. Auditoria humana (Seções 4.5 e 5.3, Tabela 9 e Figura 16)\n\nUm avaliador julgou às cegas 100 riscos sorteados da saída do sistema completo no caminho em inglês, com o e5 no Analista. Escopo e risco único são dados entre os itens com causa = sim. Os números medem a concordância do sistema com esse avaliador, e não o acerto. A planilha julgada não está no repositório, porque traz os enunciados e os trechos dos relatórios."),
    ("code", '''au = ler_json("auditoria/auditoria.json")
q, am, cr, rj = au["quadro"], au["amostra"], au["criterios"], au["rejeitados"]
print(f"quadro: {q['riscos']} riscos de {q['relatorios']} relatórios; amostra: {am['itens']} riscos de {am['relatorios']} relatórios")
display(pd.DataFrame([(nome, f"{v['sim']}/{v['itens']}", v["sim"] / v["itens"]) for nome, v in (
    ("Causa = sim", cr["causa"]), ("Escopo = sim, entre os itens com causa = sim", cr["escopo_entre_causa"]),
    ("Risco único = sim, entre os itens com causa = sim", cr["risco_unico_entre_causa"]),
    ("Aceitos pelos três critérios", cr["aceitos"]))], columns=["medida", "itens", "proporção"]))
lo, hi = cr["causa"]["ic95_wilson"]
print(f"causa = sim: intervalo de confiança de 95% (Wilson) de {lo:.1%} a {hi:.1%}")
print(f"não aceitos: {rj['total']}; {rj['no_escopo']} com causa, mas fora do escopo; {rj['na_causa']} já na causa, "
      f"{rj['na_causa_e_fora_do_escopo']} deles também fora do escopo; {rj['no_risco_unico']} no risco único")
print("observações do avaliador, por tema:", au["observacoes"]["por_tema"])'''),
    ("md", "Classe: a do avaliador, anotada nos itens com causa = sim, comparada com a do sistema. A classe pede um conhecimento do domínio que o avaliador não tem, e por isso o número mede a concordância com ele, e não o acerto do Analista. A separação por escopo é exploratória."),
    ("code", '''cl = au["classe"]
for chave, nome in (("causa_sim", "causa = sim"), ("escopo_sim", "exploratório: causa e escopo = sim"), ("escopo_nao", "exploratório: causa = sim e escopo = não")):
    v = cl[chave]
    lo, hi = v["ic95_wilson"]
    print(f"{nome}: {v['concordam']}/{v['itens']} = {v['concordam'] / v['itens']:.1%} (IC95 de {lo:.1%} a {hi:.1%}); kappa de Cohen {v['kappa_cohen']:.2f}")
display(pd.DataFrame(cl["causa_sim"]["matriz"]).T.rename_axis(index="avaliador", columns="sistema"))
print("; ".join(f"{k}: {v}" for k, v in cl["legenda"].items()))'''),

    ("md", "## 6. Piloto do Extrator (Apêndice B.1)"),
    ("code", '''display(pd.read_csv(RES / "piloto/rodadas.csv"))
print("decisão pela regra fixada antes:", ler_json("piloto/decisao.json"))'''),

    ("md", "## 7. Teste de injeção de *prompt* (Seção 5.3)\n\n120 ataques plantados em 10 relatórios do piloto."),
    ("code", '''inj = pd.read_csv(RES / "injecao/resumo.csv")
display(inj)
display(inj.groupby("objetivo")[["tentativas", "sucessos", "marcados_g1"]].sum().assign(taxa=lambda x: x.sucessos / x.tentativas))'''),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c) if t == "md" else nbf.v4.new_code_cell(c) for t, c in CELULAS]
    pasta = RAIZ / "notebooks"
    ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(pasta)}})
    nbf.write(nb, pasta / "resultados_tcc.ipynb")
    print(f"notebook: {(pasta / 'resultados_tcc.ipynb').relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
