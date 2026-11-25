"""Gera e executa notebooks/avaliacao.ipynb a partir das tabelas salvas. Nao usa GPU."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from tcc_pipeline.corpus import EXPERIMENTOS, RAIZ

PASTA = EXPERIMENTOS / "pipeline" / "avaliacao"

INICIO = f'''import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display

# resultados da avaliacao; a pasta experimentos/ nao vem com o repositorio
AVALIACAO = Path(os.environ.get("TCC_EXPERIMENTOS", "../experimentos")) / "pipeline" / "avaliacao"
TABELAS = AVALIACAO / "tabelas"
FIGURAS = AVALIACAO / "figuras"
FIGURAS.mkdir(exist_ok=True)
AZUL, LARANJA, TEXTO, SECUNDARIO, GRADE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
NOME_IDIOMA = dict(en="Inglês", pt="Português")
NOME_CONFIG = dict(C0="C0, prompt único", C1="Pipeline, extrator + analista")
NOME_MOTOR = dict(e5_logreg="e5 + LogReg", serafim335_logreg="Serafim-335m + LogReg", tfidf_svm="TF-IDF + SVM", qwen3_dinamico="Qwen3-8B dinâmico", c0="C0")
plt.rcParams.update({{"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRADE, "text.color": TEXTO,
                      "axes.labelcolor": SECUNDARIO, "xtick.color": SECUNDARIO, "ytick.color": SECUNDARIO, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"}})


def ler(nome):
    arq = TABELAS / f"{{nome}}.csv"
    return pd.read_csv(arq) if arq.exists() else None


def barras(ax, categorias, series, formato):
    """Barras agrupadas finas, com o valor escrito em cada barra: sao poucas."""
    largura = .8 / len(series)
    for i, (nome, valores, cor) in enumerate(series):
        xs = [x + i * largura - .4 + largura / 2 for x in range(len(categorias))]
        # sem valor nao e zero: o motor nao existe naquele idioma, entao nao ha barra
        ax.bar(xs, [0 if v is None else v for v in valores], width=largura - .03, color=cor, label=nome)
        for x, v in zip(xs, valores):
            if v is None:
                ax.text(x, 0, "não roda", ha="center", va="bottom", fontsize=9, color=SECUNDARIO)
            else:
                ax.text(x, v, formato.format(v), ha="center", va="bottom", fontsize=9, color=SECUNDARIO)
    ax.set_xticks(range(len(categorias)), categorias)
    ax.yaxis.grid(True, color=GRADE, linewidth=.8)
    ax.set_axisbelow(True)
'''

CELULAS = [
    ("md", """# Avaliação da pipeline

Tudo aqui vem dos arquivos em `experimentos/pipeline/avaliacao/tabelas`, sem usar GPU. Para atualizar: `uv run python scripts/analisar_avaliacao.py` e depois `uv run python scripts/gerar_notebook.py`.

**Como ler:** nada aqui é acerto sobre os relatórios, a menos que venha da auditoria. Comprovação por trecho mostra que o texto existe no documento. Concordância entre motores não diz qual deles está certo."""),
    ("code", INICIO),
    ("md", "## 1. Extração: C0 e pipeline"),
    ("code", 'e = ler("extracao"); display(e); display(ler("concentracao"))'),
    ("code", '''fig, ax = plt.subplots(figsize=(7, 3.8))
idiomas = list(e.idioma.unique())
series = [(NOME_CONFIG[c], [int(e[(e.idioma == i) & (e.configuracao == c)].riscos.iloc[0]) for i in idiomas], cor) for c, cor in (("C0", AZUL), ("C1", LARANJA))]
barras(ax, [NOME_IDIOMA[i] for i in idiomas], series, "{:d}")
ax.set_ylabel("Riscos extraídos"); ax.set_title(f"Riscos extraídos em {int(e.relatorios.iloc[0])} relatórios", loc="left"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGURAS / "riscos_por_configuracao.png", dpi=200); plt.show()'''),
    ("md", "## 2. Motores: revisão e classes\n\nNo C0 tudo vai para revisão porque ele não dá confiança, então essa taxa não se compara com a dos motores."),
    ("code", 'm = ler("motores"); display(m)'),
    ("code", '''fig, ax = plt.subplots(figsize=(7.5, 3.8))
d = m[m.motor != "c0"]
nomes = list(dict.fromkeys(d.motor))
pos = lambda i, n: float(d[(d.idioma == i) & (d.motor == n)].em_revisao.iloc[0]) * 100 if len(d[(d.idioma == i) & (d.motor == n)]) else None
barras(ax, [NOME_MOTOR[n] for n in nomes], [("Inglês", [pos("en", n) for n in nomes], AZUL), ("Português", [pos("pt", n) for n in nomes], LARANJA)], "{:.0f}%")
ax.set_ylabel("Riscos em revisão (%)"); ax.set_ylim(0, 112); ax.set_title("Parte dos riscos que vai para revisão, por motor", loc="left", pad=28); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0)
ax.tick_params(axis="x", labelsize=9); fig.tight_layout(); fig.savefig(FIGURAS / "revisao_por_motor.png", dpi=200); plt.show()'''),
    ("md", "## 3. Concordância entre motores\n\nMede se os motores dão a mesma classe aos mesmos enunciados, não se acertam."),
    ("code", 'display(ler("concordancia")); display(ler("ancora_x_motor"))'),
    ("md", "## 4. Efeito do consolidador e cobertura\n\nCobertura baixa não indica falha: muitos relatórios não tratam de todos os elementos."),
    ("code", 'display(ler("consolidador")); display(ler("cobertura"))'),
    ("md", "## 5. Estabilidade da extração\n\nCompara a rodada-base com temperatura 0,3 e duas seeds. Mede sensibilidade, não acerto."),
    ("code", 'display(ler("estabilidade"))'),
    ("md", "## 5b. Guardrails: injeção e sustentação\n\nA matriz completa está em `pipeline/MATRIZ-GUARDRAILS.md`. Os ataques são teste de robustez, separados da avaliação."),
    ("code", f'''inj = AVALIACAO.parent / "injecao" / "resumo.csv"
print("injecao ainda nao rodada" if not inj.exists() else "")
if inj.exists():
    display(pd.read_csv(inj))
sus = AVALIACAO / "sustentacao.jsonl"
print("sustentacao ainda nao medida" if not sus.exists() else "")
if sus.exists():
    s = pd.read_json(sus, lines=True)
    display(s.groupby(["idioma", "configuracao"]).agg(riscos=("fraca", "size"), marcados=("fraca", "sum"), entailment=("entailment", "mean"), contradiction=("contradiction", "mean")).reset_index())'''),
    ("md", "## 6. Auditoria humana\n\nSó aparece depois de as planilhas serem preenchidas. Precisão e acerto valem só para esta amostra, e não há medida de revocação."),
    ("code", 'for nome in ("auditoria", "auditoria_classe", "auditoria_janelas", "sustentacao_auditoria"):\n    t = ler(nome)\n    print(nome, "ainda nao preenchida" if t is None else "")\n    if t is not None:\n        display(t)'),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(t) if k == "md" else nbf.v4.new_code_cell(t) for k, t in CELULAS]
    pasta = RAIZ / "notebooks"
    pasta.mkdir(exist_ok=True)
    ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(pasta)}})
    nbf.write(nb, pasta / "avaliacao.ipynb")
    print("notebook:", pasta / "avaliacao.ipynb")


if __name__ == "__main__":
    main()
