"""E10, depois de avaliar: versao retreinada com os itens que o aluno incluiu.

A metrica do TCC e a de antes do retreino. Esta versao nao tem teste proprio, e isso fica registrado ao lado do modelo.
"""
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from tcc_pipeline.analista.embeddings import E5, embeddings
from tcc_pipeline.analista.registro import FINAL, MOTORES, S335, SELECAO
from tcc_pipeline.corpus import EXPERIMENTOS, TRADUCAO, carregar_itens
from tcc_pipeline.listas import _marcado
from tcc_pipeline.teste_neutro import carregar_gabarito

GABARITO = EXPERIMENTOS / "traducao" / "teste_neutro_rotulado.csv"
PASTA = FINAL / "retreinado"
AVISO = "Retreinado com os itens incluidos no teste neutro, DEPOIS de avaliar. A metrica reportada e a de antes do retreino. Esta versao nao tem teste proprio.\n"


def _busca(est, grade, X, y, g):
    return GridSearchCV(est, grade, cv=GroupKFold(3), scoring="f1_macro", n_jobs=2).fit(X, y, groups=g).best_estimator_


def main() -> int:
    if not (SELECAO / "resultado_teste_neutro.json").exists():
        print("Rode antes scripts/avaliar_teste_neutro.py: o retreino so vem depois da avaliacao.")
        return 2
    it = carregar_itens()
    g = carregar_gabarito(GABARITO, set(it.loc[_marcado(it.teste), "rid"]))
    novos = g[g.incluir].merge(pd.read_csv(TRADUCAO, usecols=["rid", "en", "pt"]), on="rid")
    t = pd.read_csv(FINAL / "treino.csv")
    extra = pd.DataFrame(dict(rid=novos.rid, classe=novos.classe, texto_pt=novos.pt, texto_en=novos.en, grupo=t.grupo.max() + 1 + pd.RangeIndex(len(novos))))
    t = pd.concat([t[["rid", "classe", "texto_pt", "texto_en", "grupo"]], extra], ignore_index=True)
    PASTA.mkdir(exist_ok=True)
    t.to_csv(PASTA / "treino.csv", index=False)
    (PASTA / "AVISO.txt").write_text(AVISO)
    y, grupos = t.classe.to_numpy(object), t.grupo.to_numpy()
    for idioma, nomes in MOTORES.items():
        x = t[f"texto_{idioma}"].astype(str)
        for nome in nomes:
            if nome == "qwen3_dinamico":   # sem modelo salvo: os exemplos sao o proprio treino.csv
                continue
            if nome == "tfidf_svm":
                m = _busca(make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced")),
                           {"linearsvc__C": [0.1, 1, 10]}, x.to_numpy(object), y, grupos)
            else:
                E = embeddings(E5 if nome == "e5_logreg" else S335, x.tolist())
                m = _busca(LogisticRegression(class_weight="balanced", max_iter=3000), {"C": [0.1, 1, 10, 100]}, E, y, grupos)
            destino = PASTA / idioma / nome
            destino.mkdir(parents=True, exist_ok=True)
            joblib.dump(m, destino / "classificador.joblib")
            print(f"retreinado: {idioma}/{nome}, {len(t)} itens, {len(novos)} novos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
