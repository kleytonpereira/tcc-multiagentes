"""Modelos pequenos de linguagem da selecao: gemma2:9b, mistral:7b, aya-expanse:8b, llama3.1:8b e phi4-mini:3.8b.

Roda os cinco modelos no mesmo protocolo dos demais candidatos: mesmas dobras do desenvolvimento,
mesmo prompt few-shot, nas duas versoes do Qwen3-8B (estatico, 4 exemplos; dinamico, 8 vizinhos
por Serafim-335m). Junta as predicoes as dos outros candidatos em `oof/` desta pasta e gera o
ranking dos 39 em `ranking_desenvolvimento_39.csv`.

Uso: python extensao_slm.py rodar | ranking
"""
import shutil
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI.parent.parent))
import selecao_modelos as sm  # noqa: E402

MODELOS = [("gemma2-9B", "gemma2:9b"), ("mistral-7B", "mistral:7b"), ("aya-expanse-8B", "aya-expanse:8b"),
           ("llama3.1-8B", "llama3.1:8b"), ("phi4-mini-3.8B", "phi4-mini:3.8b")]


def estatico(tag):
    def fp(C, tr, te):
        import comparacao_llm as ll
        D = C["D"].copy(); D["y"] = C["Y"]
        ex = ll.escolhe_exemplos(D, tr, "y", sm.CL, 4)
        sis = ll.monta_sistema("classe", [(D.at[i, "texto_pt"], ll.LETRAS_CLASSE[sm.CL.index(l)]) for i, l in ex])
        assert not set(C["GR"][[i for i, _ in ex]]) & set(C["GR"][te])
        r = ll.prediz(C.setdefault(("ollama", tag), ll.Ollama(tag)), sis, C["TXT"][te].tolist(), ll.LETRAS_CLASSE, sm.CL)
        P = r["P"]
        return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    return fp


def dinamico(tag):
    def fp(C, tr, te):
        import comparacao_llm as ll
        E = sm.emb(C, sm.S335)
        ol = C.setdefault(("ollama", tag), ll.Ollama(tag))
        out = []
        for k, u in enumerate(te, 1):
            viz = tr[np.argsort(-(E[tr] @ E[u]))[:8]][::-1]
            ex = [(C["TXT"][i], ll.LETRAS_CLASSE[sm.CL.index(C["Y"][i])]) for i in viz]
            p = np.array(ol.pergunta(ll.monta_sistema("classe", ex), ll.corta(C["TXT"][u]), ll.LETRAS_CLASSE)["p"])
            out.append(p / max(p.sum(), 1e-12))
            if k % 50 == 0:
                print(f"     {k}/{len(te)}", flush=True)
        return np.array(out)
    return fp


def prepara():
    novo = AQUI / "oof"
    novo.mkdir(exist_ok=True)
    for f in (AQUI.parent / "oof").glob("*.json"):
        if not (novo / f.name).exists():
            shutil.copy(f, novo / f.name)
    sm.OOF = novo
    sm.AQUI = AQUI


if __name__ == "__main__":
    prepara()
    sm.cl.fixa_sementes(sm.SEED)
    C = sm.carrega()
    print(f"dev {len(C['dev'])} | candidatos ja medidos {len(list(sm.OOF.glob('*.json')))}", flush=True)
    if sys.argv[1] == "rodar":
        for nome, tag in MODELOS:
            for versao, f in [("estático", estatico), ("dinâmico (kNN)", dinamico)]:
                try:
                    sm.registra(C, f"{nome} few-shot {versao}", "7. LLM e decisão", 5, f(tag))
                except Exception as e:
                    print(f"{nome} {versao} FALHOU: {type(e).__name__}: {str(e)[:300]}", flush=True)
            o = C.pop(("ollama", tag), None)
            if o is not None:
                o.descarrega()
            sm.cl.libera()
    elif sys.argv[1] == "ranking":
        import pandas as pd
        sm.escolher(C)
        (AQUI / "ranking_desenvolvimento.csv").rename(AQUI / "ranking_desenvolvimento_39.csv")
        (AQUI / "ESCOLHA.json").rename(AQUI / "ESCOLHA_39.json")
        print(pd.read_csv(AQUI / "ranking_desenvolvimento_39.csv").shape)
