"""Apoio do notebook comparacao_modelos.ipynb: dados, quase-duplicatas, splits, metricas, estatistica.

Tudo o que e logica de dados/avaliacao fica aqui; o notebook mostra a narrativa e as celulas dos
modelos. Reaproveita de v3_muitos_exemplos.py a regra de quase-duplicata (SequenceMatcher >= 0,85
sobre texto normalizado) e do REFERENCIA_pipeline_classificacao.ipynb a organizacao por grupo.
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DADOS = BASE / "datasets-sei"
TRAD = BASE / "traducao"
CACHE = BASE / "cache_nb"
CACHE.mkdir(exist_ok=True)
SEED = 42

CLASSES = ["Product Engineering", "Development Environment", "Program Constraints"]
SIGLA = {"PE": "Product Engineering", "DE": "Development Environment", "PC": "Program Constraints"}
CLASSE_PT = {"Product Engineering": "Engenharia de Produto",
             "Development Environment": "Ambiente de Desenvolvimento",
             "Program Constraints": "Restrições de Programa"}
ELEM_CLASSE = {  # taxonomia do SEI (Carr et al., 1993)
    "Requirements": "Product Engineering", "Design": "Product Engineering",
    "Code and Unit Test": "Product Engineering", "Integration and Test": "Product Engineering",
    "Engineering Specialties": "Product Engineering",
    "Development Process": "Development Environment", "Development System": "Development Environment",
    "Management Process": "Development Environment", "Management Methods": "Development Environment",
    "Work Environment": "Development Environment",
    "Resources": "Program Constraints", "Contract": "Program Constraints",
    "Program Interfaces": "Program Constraints"}
ELEMENTOS = list(ELEM_CLASSE)


def libera():
    """Libera GPU/RAM entre modelos pesados (6 GB de VRAM: requisito, nao otimizacao)."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def fixa_sementes(seed=SEED):
    import os, random
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- dados
def norm(t: str) -> str:
    """Mesma normalizacao de v3_muitos_exemplos.norm (base da regra de quase-duplicata)."""
    return re.sub(r"[^a-z ]", "", str(t).lower().replace("​", "")).strip()


def _sha(*partes) -> str:
    h = hashlib.sha1()
    for p in partes:
        h.update(str(p).encode("utf-8"))
    return h.hexdigest()[:10]


def carregar_dados(llis_integral_sem_pt: str = "excluir") -> tuple[pd.DataFrame, dict]:
    """Monta o DataFrame unico D (uma linha por item) e um dict de contagens para declarar no texto.

    Colunas: rid, fonte, origem ('garcia'|'prata'), texto_en, texto_pt, pt_valido, estudo,
    ouro_classe/ouro_elemento (Garcia; e, depois, os 100 do teste neutro), prata_incluir,
    prata_classe, prata_elemento, prata_acordo, teste100.
    `pt_valido` so e True quando a traducao em traducao_final.csv foi feita sobre o MESMO texto
    em ingles que foi rotulado (os 106 itens LLIS integrais sem retraducao ficam False: Passo B adiado).
    llis_integral_sem_pt: 'excluir' (padrao) ou 'en' (usa o ingles no lugar do portugues).
    """
    info = {}
    # --- Garcia (ouro): rid GA001.. na ordem do CSV (conferido: en identico linha a linha)
    G = pd.read_csv(DADOS / "sei_garcia_230.csv")
    T = pd.read_csv(TRAD / "traducao_final.csv")
    tg = T[T.fonte == "garcia"].sort_values("rid").reset_index(drop=True)
    assert len(tg) == len(G) and (tg.en.values == G.Risks.values).all(), "ordem Garcia diverge"
    garcia = pd.DataFrame({
        "rid": tg.rid.values, "fonte": "garcia", "origem": "garcia",
        "texto_en": G.Risks.values, "texto_pt": tg.pt.values, "estudo": G.Study.values,
        "ouro_classe": G.classe.values, "ouro_elemento": G.elemento.values,
        "prata_incluir": np.nan, "prata_classe": None, "prata_elemento": None,
        "prata_acordo": None})
    # --- prata: corpus (PERIL+McConnell) + LLIS; a versao integral substitui o mesmo rid
    C = pd.read_csv(BASE / "rotulagem_corpus" / "corpus_rotulado.csv")
    L = pd.read_csv(BASE / "rotulagem_llis" / "corpus_rotulado.csv")
    LI = pd.read_csv(BASE / "rotulagem_llis_integral" / "corpus_rotulado.csv")
    S = pd.concat([C, L[~L.rid.isin(LI.rid)], LI], ignore_index=True)
    assert S.rid.is_unique
    info["prata_total"] = len(S)
    info["llis_integral_substitui"] = len(LI)
    Tm = T.set_index("rid")
    pt, valido = [], []
    for rid, txt in zip(S.rid, S.texto):
        if rid in Tm.index and str(Tm.at[rid, "en"]).strip() == str(txt).strip():
            pt.append(Tm.at[rid, "pt"]); valido.append(True)
        else:
            pt.append(None); valido.append(False)
    prata = pd.DataFrame({
        "rid": S.rid.values, "fonte": S.fonte.values, "origem": "prata",
        "texto_en": S.texto.values, "texto_pt": pt, "estudo": None,
        "ouro_classe": None, "ouro_elemento": None,
        "prata_incluir": S.voto_incluir.astype(float).values,
        "prata_classe": S.voto_classe.map(SIGLA).values,
        "prata_elemento": S.voto_elemento.values,
        "prata_acordo": S.acordo_classe.values})
    prata["pt_valido"] = valido
    garcia["pt_valido"] = True
    D = pd.concat([garcia, prata], ignore_index=True)
    teste = pd.read_csv(TRAD / "teste_ids.csv")
    D["teste100"] = D.rid.isin(teste.rid)
    if llis_integral_sem_pt == "en":
        m = ~D.pt_valido & D.texto_pt.isna()
        D.loc[m, "texto_pt"] = D.loc[m, "texto_en"]
        D.loc[m, "pt_valido"] = True
        info["usa_ingles_no_lugar_do_pt"] = int(m.sum())
    D["uid"] = np.arange(len(D))
    info["teste100_na_prata"] = int((D.teste100 & (D.origem == "prata")).sum())
    inc = (D.origem == "prata") & (D.prata_incluir == 1)
    info["prata_incluida_voto"] = int(inc.sum())
    info["prata_incluida_sem_pt"] = int((inc & ~D.pt_valido).sum())
    info["prata_incluida_sem_voto_classe"] = int((inc & D.prata_classe.isna()).sum())
    return D, info


_BOOL = {"true": True, "1": True, "sim": True, "s": True, "verdadeiro": True,
         "false": False, "0": False, "nao": False, "não": False, "n": False, "falso": False}


def carregar_gabarito(caminho: Path | str, D: pd.DataFrame) -> pd.DataFrame:
    """Le teste_neutro_rotulado.csv (rotulos humanos do aluno). Valida e normaliza.

    Aceita classe por nome em ingles ou sigla (PE/DE/PC); elemento pelos 13 nomes. Linhas sem
    `incluir` sao tratadas como nao rotuladas (avisa e ignora). Devolve DataFrame indexado por rid.
    """
    caminho = Path(caminho)
    g = pd.read_csv(caminho, dtype=str).fillna("")
    for c in ("rid", "incluir", "classe", "elemento"):
        if c not in g.columns:
            raise ValueError(f"gabarito sem a coluna obrigatoria '{c}'")
    g["rid"] = g.rid.str.strip()
    teste_ids = set(D.loc[D.teste100, "rid"])
    fora = sorted(set(g.rid) - teste_ids)
    if fora:
        raise ValueError(f"rids fora dos 100 do teste neutro: {fora[:5]}")
    nao = g.incluir.str.strip() == ""
    if nao.any():
        print(f"AVISO: {int(nao.sum())} linhas sem 'incluir' ficam fora (nao rotuladas).")
    g = g[~nao].copy()
    g["ouro_incluir"] = g.incluir.str.strip().str.lower().map(_BOOL)
    if g.ouro_incluir.isna().any():
        raise ValueError("valores invalidos em 'incluir'")

    def cls(v):
        v = v.strip()
        if v.upper() in SIGLA:
            return SIGLA[v.upper()]
        for c in CLASSES:
            if v.lower() == c.lower():
                return c
        return None

    def elm(v):
        for e in ELEMENTOS:
            if v.strip().lower() == e.lower():
                return e
        return None

    g["ouro_classe"] = g.classe.map(cls)
    g["ouro_elemento"] = g.elemento.map(elm)
    ruim = g[g.ouro_classe.isna() | g.ouro_elemento.isna()]
    if len(ruim):
        raise ValueError(f"classe/elemento invalidos em {ruim.rid.tolist()[:5]}")
    inc = g[g.ouro_elemento.map(ELEM_CLASSE) != g.ouro_classe]
    if len(inc):
        print(f"AVISO: classe e elemento incoerentes em {inc.rid.tolist()[:8]}")
    if "pt" not in g.columns:
        g["pt"] = ""
    if g.rid.duplicated().any():
        raise ValueError("rid duplicado no gabarito")
    return g.set_index("rid")


def aplicar_gabarito(D: pd.DataFrame, gab: pd.DataFrame) -> pd.DataFrame:
    """Preenche ouro_* nos 100 do teste (modo final) e usa o `pt` da planilha que o aluno viu."""
    D = D.copy()
    D["ouro_incluir"] = np.where(D.origem == "garcia", 1.0, np.nan)
    m = D.rid.isin(gab.index)
    D.loc[m, "ouro_classe"] = D.loc[m, "rid"].map(gab.ouro_classe)
    D.loc[m, "ouro_elemento"] = D.loc[m, "rid"].map(gab.ouro_elemento)
    D.loc[m, "ouro_incluir"] = D.loc[m, "rid"].map(gab.ouro_incluir.astype(float))
    pt = D.loc[m, "rid"].map(gab.pt.replace("", np.nan))
    ok = pt.notna()
    D.loc[pt[ok].index, "texto_pt"] = pt[ok]
    D.loc[pt[ok].index, "pt_valido"] = True
    return D


# ------------------------------------------------------------ quase-duplicatas
def grupos_quase_duplicatas(textos, limiar: float = 0.85, nome_cache: str = "grupos") -> np.ndarray:
    """Grupo (componente conexa) de quase-duplicatas: SequenceMatcher.ratio >= limiar sobre `norm`.

    Candidatos por cosseno de n-gramas de caracteres (acelera de ~3,4 M pares para alguns milhares),
    confirmacao exata com SequenceMatcher (mesma regra de v3_muitos_exemplos.dobras). Cache em disco
    pela assinatura dos textos.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    tx = [norm(t) for t in textos]
    arq = CACHE / f"{nome_cache}_{_sha(limiar, len(tx), *tx)}.npy"
    if arq.exists():
        return np.load(arq)
    n = len(tx)
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True).fit_transform(
        [t if t else "_" for t in tx])
    pai = list(range(n))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    cand = 0
    for ini in range(0, n, 500):
        S = (X[ini:ini + 500] @ X.T).tocoo()
        for a, b, v in zip(S.row + ini, S.col, S.data):
            if b <= a or v < 0.35:
                continue
            la, lb = len(tx[a]), len(tx[b])
            if 2 * min(la, lb) / max(la + lb, 1) < limiar:      # limite superior do ratio
                continue
            cand += 1
            if SequenceMatcher(None, tx[a], tx[b]).ratio() >= limiar:
                pai[raiz(a)] = raiz(b)
    g = np.array([raiz(i) for i in range(n)])
    _, g = np.unique(g, return_inverse=True)
    np.save(arq, g)
    return g


# ---------------------------------------------------------------------- splits
def splits_cv(pool_ouro: np.ndarray, pool_extra: np.ndarray, y_estrat, grupos: np.ndarray,
              n_splits: int = 5, n_repeats: int = 4, seed: int = SEED):
    """Gera (rep, fold, treino, teste). Teste = so itens de `pool_ouro` (humano).

    Dobras estratificadas por classe e AGRUPADAS por quase-duplicata (StratifiedGroupKFold).
    `pool_extra` (a prata) entra no treino, exceto itens cujo grupo caiu no teste da dobra.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    pool_ouro = np.asarray(pool_ouro)
    pool_extra = np.asarray(pool_extra, dtype=int)
    g_extra = grupos[pool_extra] if len(pool_extra) else np.array([], dtype=int)
    for r in range(n_repeats):
        sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (a, b) in enumerate(sg.split(pool_ouro, y_estrat, groups=grupos[pool_ouro])):
            te = pool_ouro[b]
            proib = set(grupos[te].tolist())
            extra = pool_extra[[g not in proib for g in g_extra]] if len(pool_extra) else pool_extra
            yield r, k, np.concatenate([pool_ouro[a], extra]).astype(int), te.astype(int)


# --------------------------------------------------------------------- metricas
def _codigos(y, p, rotulos):
    m = {l: i for i, l in enumerate(rotulos)}
    return (np.array([m.get(v, -1) for v in y]), np.array([m.get(v, -1) for v in p]))


def f1_macro(y, p, rotulos=None) -> float:
    rotulos = sorted(set(y) | set(p)) if rotulos is None else rotulos
    yi, pi = _codigos(y, p, rotulos)
    k = len(rotulos)
    cm = np.bincount(np.where(pi < 0, k, pi) + (k + 1) * yi, minlength=(k + 1) * (k + 1)).reshape(k + 1, k + 1)
    cm = cm[:k, :]
    tp = np.diag(cm[:, :k]).astype(float)
    fn = cm.sum(1) - tp
    fp = cm[:, :k].sum(0) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)))


def acuracia(y, p) -> float:
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def ic_bootstrap(y, p, metrica: str = "f1", n_boot: int = 2000, seed: int = SEED, rotulos=None):
    """IC 95% por bootstrap sobre os ITENS (percentis 2,5 e 97,5). metrica: 'f1' ou 'acc'."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    if n < 5:
        return (np.nan, np.nan)
    rotulos = sorted(set(y) | set(p)) if rotulos is None else rotulos
    yi, pi = _codigos(y, p, rotulos)
    k = len(rotulos)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    if metrica == "acc":
        v = (yi[idx] == pi[idx]).mean(1)
    else:
        yy, pp = yi[idx], np.where(pi[idx] < 0, k, pi[idx])
        off = (np.arange(n_boot)[:, None] * (k + 1) * (k + 1))
        cm = np.bincount((off + yy * (k + 1) + pp).ravel(), minlength=n_boot * (k + 1) ** 2)
        cm = cm.reshape(n_boot, k + 1, k + 1)[:, :k, :].astype(float)
        tp = np.einsum("bii->bi", cm[:, :, :k])
        fn = cm.sum(2) - tp
        fp = cm[:, :, :k].sum(1) - tp
        den = 2 * tp + fp + fn
        v = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0).mean(1)
    return tuple(np.percentile(v, [2.5, 97.5]))


def mcnemar_exato(y, pa, pb) -> dict:
    """McNemar exato sobre predicoes fora de dobra, no mesmo conjunto de itens."""
    from statsmodels.stats.contingency_tables import mcnemar
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    a, b = pa == y, pb == y
    t = np.array([[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]])
    r = mcnemar(t, exact=True)
    return dict(a_so=int(t[0, 1]), b_so=int(t[1, 0]), ambos=int(t[0, 0]), nenhum=int(t[1, 1]),
                p=float(r.pvalue), n=len(y))


def alpha_krippendorff_nominal(matriz) -> float:
    """alpha de Krippendorff (nominal). matriz: (avaliadores x unidades); None/NaN = ausente."""
    M = [[v for v in col if v is not None and not (isinstance(v, float) and np.isnan(v))]
         for col in np.asarray(matriz, dtype=object).T]
    cats = sorted({v for col in M for v in col}, key=str)
    ix = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for col in M:
        m = len(col)
        if m < 2:
            continue
        cnt = Counter(col)
        for c, nc in cnt.items():
            for k, nk in cnt.items():
                o[ix[c], ix[k]] += (nc * (nk - (1 if c == k else 0))) / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    do = o.sum() - np.trace(o)
    de = (n_c.sum() ** 2 - (n_c ** 2).sum()) / (n - 1)
    return float(1 - do / de) if de > 0 else float("nan")


# --------------------------------------------------------------------- embeddings
def embeddings(model_id: str, textos, batch: int = 16, max_len: int | None = None) -> np.ndarray:
    """Embeddings normalizados, em cache com nome = modelo + hash dos textos (trocar o encoder nao
    reaproveita cache velho: erro silencioso apontado em COMO_MONTEI_O_NOTEBOOK.md)."""
    textos = [str(t) for t in textos]
    arq = CACHE / f"emb_{model_id.split('/')[-1]}_{_sha(model_id, max_len, *textos)}.npy"
    if arq.exists():
        return np.load(arq)
    from sentence_transformers import SentenceTransformer
    import torch
    m = SentenceTransformer(model_id, device="cuda" if torch.cuda.is_available() else "cpu")
    if max_len:
        m.max_seq_length = max_len
    # ordena por tamanho para reduzir padding
    ordem = np.argsort([len(t) for t in textos])
    E = m.encode([textos[i] for i in ordem], batch_size=batch, normalize_embeddings=True,
                 show_progress_bar=False)
    out = np.zeros_like(E)
    out[ordem] = E
    np.save(arq, out)
    del m
    libera()
    return out


# ------------------------------------------------------------------- registro
class Registro:
    """Registro central: linhas (modelo, grupo, tarefa, setting, metrica ...) e predicoes por item."""

    def __init__(self, modo: str):
        self.modo = modo
        self.linhas: list[dict] = []
        self.pred: dict[tuple, np.ndarray] = {}      # (modelo, setting, tarefa) -> array de rotulos por uid
        self.obs: dict[tuple, str] = {}

    def add(self, modelo, grupo, tarefa, setting, y, p, uids, folds_f1=None, obs="", n_treino=None):
        y, p = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
        rot = CLASSES if tarefa == "classe" else ELEMENTOS
        base = dict(modelo=modelo, grupo=grupo, tarefa=tarefa, setting=setting, modo=self.modo,
                    n=len(y), obs=obs, n_treino=n_treino)
        f1, acc = f1_macro(y, p, rot), acuracia(y, p)
        lo, hi = ic_bootstrap(y, p, "f1", rotulos=rot)
        alo, ahi = ic_bootstrap(y, p, "acc", rotulos=rot)
        self.linhas.append({**base, "metrica": "f1_macro", "valor": f1, "ic_lo": lo, "ic_hi": hi,
                            "folds_media": None if folds_f1 is None else float(np.mean(folds_f1)),
                            "folds_dp": None if folds_f1 is None else float(np.std(folds_f1)),
                            "n_folds": None if folds_f1 is None else len(folds_f1)})
        self.linhas.append({**base, "metrica": "acuracia", "valor": acc, "ic_lo": alo, "ic_hi": ahi})
        # uid -> predicao (a avaliacao de um modelo cobre so os itens do teste)
        self.pred[(modelo, setting, tarefa)] = dict(zip(np.asarray(uids).tolist(), p.tolist()))
        print(f"  {modelo:<38} {tarefa:<8} F1 {f1:.3f} [{lo:.3f}, {hi:.3f}]  acc {acc:.3f}  n={len(y)}"
              + (f"  | folds {np.mean(folds_f1):.3f}±{np.std(folds_f1):.3f} (k={len(folds_f1)})"
                 if folds_f1 is not None else "") + (f"  {obs}" if obs else ""))
        return f1

    def df(self) -> pd.DataFrame:
        return pd.DataFrame(self.linhas)


def avalia_cv(reg: Registro, nome, grupo, fp, y_all, splits, tarefa, setting, obs="", versao=None):
    """Roda `fp(tr, te) -> predicoes` em cada dobra. Predicoes da repeticao 0 formam o fora-de-dobra
    (uma predicao por item: base do bootstrap e do McNemar); todas as dobras dao media e desvio.
    `versao` (str) liga o cache em disco por dobra: so para modelos caros; mude-a ao mudar o modelo."""
    y_all = np.asarray(y_all, dtype=object)
    rot = CLASSES if tarefa == "classe" else ELEMENTOS
    f1s, uids, preds, ntr = [], [], [], []
    t0 = time.time()
    for r, k, tr, te in splits:
        arq = None
        if versao:
            arq = CACHE / "folds" / f"{_sha(nome, versao, setting, tarefa, r, k, len(tr), len(te), tr.sum(), te.sum())}.json"
            arq.parent.mkdir(exist_ok=True)
        if arq is not None and arq.exists():
            p = np.asarray(json.loads(arq.read_text()), dtype=object)
        else:
            p = np.asarray(fp(tr, te), dtype=object)
            if arq is not None:
                arq.write_text(json.dumps(p.tolist(), ensure_ascii=False))
        f1s.append(f1_macro(y_all[te], p, rot))
        ntr.append(len(tr))
        if r == 0:
            uids += te.tolist(); preds += p.tolist()
    uids = np.array(uids)
    reg.add(nome, grupo, tarefa, setting, y_all[uids], preds, uids,
            folds_f1=f1s if len(f1s) > 1 else None,
            obs=(obs + f" {time.time() - t0:.0f}s").strip(), n_treino=int(np.mean(ntr)))
    return f1s


def avalia_direto(reg: Registro, nome, grupo, p, te, y_all, tarefa, setting, obs="", n_treino=None):
    """Modelo sem treino (ou treino fora da avaliacao): predicao direta sobre `te`."""
    y_all = np.asarray(y_all, dtype=object)
    reg.add(nome, grupo, tarefa, setting, y_all[te], p, np.asarray(te), obs=obs, n_treino=n_treino)


# ------------------------------------------------------------------- cenarios
def treinavel_prata(D: pd.DataFrame) -> np.ndarray:
    """uids da prata aproveitaveis no treino: incluida pelo voto, com voto de classe, texto em PT
    valido e que NAO e um dos 100 do teste neutro (anti-vazamento 1)."""
    m = ((D.origem == "prata") & (D.prata_incluir == 1) & D.prata_classe.notna()
         & D.pt_valido & ~D.teste100)
    return D.uid[m].to_numpy()


def montar_cenarios(D: pd.DataFrame, grupos: np.ndarray, modo: str, n_splits=5, n_repeats=4):
    """Devolve (cenarios, fewshot_pool, info).

    cenario = dict(nome, descricao, splits=[(rep, fold, treino, teste)], alvo='ouro'|'prata').
    Preliminar: alvo = Garcia (ouro humano) por CV agrupada; reliability = Garcia->prata.
    Final: alvo = os 100 do teste neutro rotulados pelo aluno (um unico split por modelo).
    """
    pr = treinavel_prata(D)
    gar = D.uid[D.origem == "garcia"].to_numpy()
    info = {"prata_treinavel": len(pr), "garcia": len(gar)}
    cen = []

    def cv(nome, desc, extra):
        sp = list(splits_cv(gar, extra, D.loc[gar, "ouro_classe"].to_numpy(), grupos,
                            n_splits=n_splits, n_repeats=n_repeats))
        cen.append(dict(nome=nome, descricao=desc, splits=sp, alvo="ouro"))

    if modo == "preliminar":
        cv("S1 Garcia→Garcia", "treino: dobras do Garcia; teste: dobra do Garcia", np.array([], dtype=int))
        cv("S2 Garcia+prata→Garcia", "treino: dobras do Garcia + prata limpa; teste: dobra do Garcia", pr)
        # S3: treino so na prata; teste: todo o Garcia (grupos do Garcia ja nao tem prata: conferido)
        proib = set(grupos[gar].tolist())
        tr3 = pr[[g not in proib for g in grupos[pr]]]
        info["S3_removidos_por_grupo"] = int(len(pr) - len(tr3))
        cen.append(dict(nome="S3 prata→Garcia", descricao="treino: so a prata; teste: todo o Garcia",
                        splits=[(0, 0, tr3, gar)], alvo="ouro"))
        pool_fs = tr3
    elif modo == "final":
        te_ok = D.uid[D.teste100 & D.ouro_classe.notna() & (D.ouro_incluir == 1) & D.pt_valido].to_numpy()
        info["teste_n_rotulado_incluido"] = len(te_ok)
        proib = set(grupos[te_ok].tolist())
        info["removidos_por_grupo_do_teste"] = int(sum(g in proib for g in grupos[pr])
                                                   + sum(g in proib for g in grupos[gar]))
        def lim(a):
            return a[[g not in proib for g in grupos[a]]]
        for nome, desc, tr in [("F1 Garcia→teste", "treino: Garcia", lim(gar)),
                               ("F2 Garcia+prata→teste", "treino: Garcia + prata (sem os 100)",
                                np.concatenate([lim(gar), lim(pr)])),
                               ("F3 prata→teste", "treino: so a prata", lim(pr))]:
            cen.append(dict(nome=nome, descricao=desc, splits=[(0, 0, tr, te_ok)], alvo="ouro"))
        pool_fs = np.concatenate([lim(gar), lim(pr)])
    else:
        raise ValueError("modo deve ser 'preliminar' ou 'final'")
    # reliability (validade != reliability): modelo treinado no ouro, comparado ao voto da prata
    proib_g = set(grupos[gar].tolist())
    te_p = pr[[g not in proib_g for g in grupos[pr]]]
    cen.append(dict(nome="R Garcia→prata (reliability)", descricao="treino: Garcia; 'acerto' contra o VOTO dos LLMs: "
                    "concordancia, nao validade", splits=[(0, 0, gar, te_p)], alvo="prata"))
    return cen, pool_fs, info


def votos_modelos(rids) -> pd.DataFrame:
    """Votos de cada chat (claude/chatgpt/gemini) e o voto majoritario para os rids dados, ja com a
    versao integral da LLIS no lugar da truncada. SO para o modo final (avaliar o rotulador)."""
    C = pd.read_csv(BASE / "rotulagem_corpus" / "corpus_rotulado.csv")
    L = pd.read_csv(BASE / "rotulagem_llis" / "corpus_rotulado.csv")
    LI = pd.read_csv(BASE / "rotulagem_llis_integral" / "corpus_rotulado.csv")
    S = pd.concat([C, L[~L.rid.isin(LI.rid)], LI], ignore_index=True).set_index("rid")
    S = S.loc[[r for r in rids if r in S.index]]
    out = pd.DataFrame(index=S.index)
    for m in ("claude", "chatgpt", "gemini"):
        out[f"{m}_incluir"] = S[f"{m}_incluir"]
        out[f"{m}_classe"] = S[f"{m}_classe"].map(SIGLA)
        out[f"{m}_elemento"] = S[f"{m}_elemento"]
    out["voto_incluir"] = S.voto_incluir
    out["voto_classe"] = S.voto_classe.map(SIGLA)
    out["voto_elemento"] = S.voto_elemento
    return out
