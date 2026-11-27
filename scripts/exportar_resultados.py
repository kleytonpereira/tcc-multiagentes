"""Exporta para resultados/ os números do TCC, só agregados: nenhum texto dos datasets sai daqui.

Precisa da pasta de experimentos com os dados (TCC_EXPERIMENTOS). Quem tiver os dados e rodar os
experimentos de reproducao/ obtém, com este script, os mesmos arquivos que estão no repositório.

Uso: uv run --no-sync python scripts/exportar_resultados.py
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter

import pandas as pd

from tcc_pipeline.corpus import DADOS, EXPERIMENTOS, RAIZ

SAIDA = RAIZ / "resultados"
MODELOS_VOTO = ["claude", "chatgpt", "gemini"]


def alfa_nominal(linhas) -> float:
    """Alfa de Krippendorff para dados nominais; aceita respostas faltantes (None)."""
    o = Counter()
    for r in linhas:
        v = [x for x in r if x is not None and x == x and x != "None"]
        if len(v) < 2:
            continue
        for i, a in enumerate(v):
            for j, b in enumerate(v):
                if i != j:
                    o[(a, b)] += 1 / (len(v) - 1)
    n = sum(o.values())
    nc = Counter()
    for (a, _), w in o.items():
        nc[a] += w
    do = sum(w for (a, b), w in o.items() if a != b) / n
    de = sum(nc[a] * nc[b] for a in nc for b in nc if a != b) / (n * (n - 1))
    return 1 - do / de


def contagens():
    itens = pd.read_csv(EXPERIMENTOS / "traducao" / "itens.csv", usecols=["rid", "fonte", "teste"])
    itens["base"] = itens.fonte.str.replace(r"_\dED$|_\ded$", "", regex=True).replace({"peril": "PERIL"})
    treino = pd.read_csv(EXPERIMENTOS / "selecao" / "modelo_final" / "treino.csv", usecols=["rid", "origem", "divisao"])
    t = treino.merge(itens[["rid", "base"]], on="rid", how="left")
    t.loc[t.origem == "garcia", "base"] = "garcia"
    longos = len(pd.read_csv(EXPERIMENTOS / "datasets-sei" / "llis_longos_extrator.csv"))
    limpos = len(pd.read_csv(DADOS / "relatorios_limpos.csv"))
    piloto = len(pd.read_csv(DADOS / "relatorios_piloto.csv"))
    return {
        "treino_por_base": t.base.value_counts().to_dict(),
        "treino_total": len(treino),
        "divisao": treino.divisao.replace({"cofre": "teste"}).value_counts().to_dict(),
        "traduzidos_por_base": itens.base.value_counts().to_dict(),
        "traduzidos_total": len(itens),
        "teste_neutro": int(itens.teste.sum()),
        "relatorios_longos": longos,
        "relatorios_bloqueados": longos - limpos,
        "relatorios_restantes": limpos,
        "relatorios_piloto": piloto,
        "relatorios_avaliacao": limpos - piloto,
    }


def entraram_por_fonte():
    """Itens incluídos no corpus final: a votação com texto integral das lições longas substitui a primeira."""
    c = [pd.read_csv(EXPERIMENTOS / p / "corpus_rotulado.csv") for p in ("rotulagem_corpus", "rotulagem_llis", "rotulagem_llis_integral")]
    s = pd.concat([c[0], c[1][~c[1].rid.isin(c[2].rid)], c[2]], ignore_index=True)
    s["base"] = s.fonte.astype(str).str.replace(r"_\d(ED|ed)$", "", regex=True)
    return s[s.voto_incluir == True].base.value_counts().to_dict()  # noqa: E712


def acordo_por_fonte():
    entraram = entraram_por_fonte()
    linhas = []
    for pasta in ("rotulagem_corpus", "rotulagem_llis"):
        d = pd.read_csv(EXPERIMENTOS / pasta / "corpus_rotulado.csv")
        d["base"] = d.fonte.astype(str).str.replace(r"_\d(ED|ed)$", "", regex=True)
        for base, g in d.groupby("base"):
            inc = g[[f"{m}_incluir" for m in MODELOS_VOTO]].astype(str).values.tolist()
            gi = g[g.voto_incluir == True]  # noqa: E712
            cl = gi[[f"{m}_classe" for m in MODELOS_VOTO]]
            linhas.append(dict(fonte=base, itens=len(g), entraram=int(entraram.get(base, 0)), incluidos_na_primeira_votacao=int(len(gi)),
                               alfa_inclusao=round(alfa_nominal(inc), 3),
                               alfa_classe=round(alfa_nominal(cl.where(cl.notna(), None).values.tolist()), 3)))
    return pd.DataFrame(linhas)


def acerto_do_voto():
    """Voto e modelos isolados contra o rótulo humano (224 itens, 4 dobras sem vazamento)."""
    sys.path[:0] = [str(EXPERIMENTOS), str(EXPERIMENTOS / "prompts")]
    import comparar_v3 as c  # noqa: E402
    df = c.v3df()
    r = {"itens": len(df), "voto": round(float((df.voto_classe == df.gold_classe).mean()), 3)}
    for m in MODELOS_VOTO:
        r[m] = round(float((df[f"{m}_classe"] == df.gold_classe).mean()), 3)
    acordo = df.apply(lambda x: Counter([x[f"{m}_classe"] for m in MODELOS_VOTO]).most_common(1)[0][1], axis=1)
    for k, nome in ((3, "tres_de_acordo"), (2, "dois_de_tres")):
        m = acordo == k
        r[nome] = {"acertos": int((df[m].voto_classe == df[m].gold_classe).sum()), "itens": int(m.sum())}
    return r


def g3_por_configuracao():
    linhas = []
    for arq in sorted((EXPERIMENTOS / "pipeline" / "avaliacao" / "riscos").glob("*.jsonl")):
        idioma, config, motor = arq.stem.split("_", 2)
        c = Counter()
        n = em_revisao = 0
        for linha in arq.read_text().splitlines():
            r = json.loads(linha)
            n += 1
            em_revisao += bool(r["revisao"])
            c.update(r["motivos_revisao"])
        linhas.append(dict(idioma=idioma, configuracao=config, motor=motor, riscos=n, em_revisao=em_revisao, **c))
    return pd.DataFrame(linhas).fillna(0)


def c0_x_sistema(limiar: int = 90):
    """Caminho em inglês: trechos da configuração sem Consolidador que também aparecem com prompt único."""
    from rapidfuzz import fuzz
    pasta = EXPERIMENTOS / "pipeline" / "avaliacao" / "riscos"

    def por_documento(arq):
        d = {}
        for linha in (pasta / arq).read_text().splitlines():
            r = json.loads(linha)
            d.setdefault(r["documento"], []).append(r)
        return d
    c1, c0 = por_documento("en_C1_e5_logreg.jsonl"), por_documento("en_C0_c0.jsonl")
    n = comum = mesma_classe = 0
    for doc, riscos in c1.items():
        for r in riscos:
            n += 1
            nota, par = max(((max(fuzz.partial_ratio(a, b) for a in r["trechos"] for b in q["trechos"]), q) for q in c0.get(doc, [])),
                            key=lambda x: x[0], default=(0, None))
            if par is not None and nota >= limiar:
                comum += 1
                mesma_classe += par["classe"] == r["classe"]
    d1, d0 = set(c1), set(c0)
    return dict(relatorios_com_risco_nos_dois=len(d1 & d0), relatorios_com_risco_em_um=len(d1 ^ d0), riscos_sem_consolidador=n,
                trechos_em_comum=comum, fracao_em_comum=round(comum / n, 3), mesma_classe=mesma_classe,
                fracao_mesma_classe=round(mesma_classe / comum, 3), limiar_semelhanca=limiar)


def rodadas_do_piloto():
    pil = EXPERIMENTOS / "pipeline"
    p = json.loads((pil / "piloto" / "resultado_piloto.json").read_text())
    rodadas = list(p["rodadas"])
    for arq in sorted((pil / "extensao_extrator" / "piloto").glob("rodada_*.json")):
        rodadas.append(json.loads(arq.read_text())["resumo_rodada"])
    campos = ["modelo", "ancoras", "janelas", "janelas_json_invalido", "janelas_fora_de_escopo", "documentos_sem_risco", "aprovados", "trechos_nao_encontrados", "segundos"]
    return pd.DataFrame(rodadas)[campos], p["decisao"]


def copiar(origem, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(origem, destino)


def main():
    if SAIDA.exists():
        shutil.rmtree(SAIDA)
    (SAIDA / "dados").mkdir(parents=True)
    (SAIDA / "dados" / "contagens.json").write_text(json.dumps(contagens(), indent=1, ensure_ascii=False))
    (SAIDA / "voto").mkdir()
    acordo_por_fonte().to_csv(SAIDA / "voto" / "acordo_por_fonte.csv", index=False)
    (SAIDA / "voto" / "acerto_rotulo_humano.json").write_text(json.dumps(acerto_do_voto(), indent=1))
    sel = EXPERIMENTOS / "selecao"
    for origem, nome in [(sel / "extensao_slm" / "ranking_desenvolvimento_39.csv", "ranking_desenvolvimento.csv"),
                         (sel / "extensao_slm" / "ESCOLHA_39.json", "escolha.json"),
                         (sel / "resultado_cofre_extensao.json", "conjunto_de_teste.json"),
                         (sel / "resultado_cofre_en.json", "conjunto_de_teste_en.json"),
                         (sel / "limiares_desenvolvimento.json", "limiares.json"),
                         (sel / "limiares_desenvolvimento_en.json", "limiares_en.json"),
                         (sel / "comparacao_idiomas.json", "comparacao_idiomas.json"),
                         (sel / "extensao_elemento" / "ranking_elemento.csv", "ranking_elemento.csv")]:
        copiar(origem, SAIDA / "selecao" / nome)
    av = EXPERIMENTOS / "pipeline" / "avaliacao"
    for arq in (av / "tabelas").glob("*.csv"):
        copiar(arq, SAIDA / "avaliacao" / "tabelas" / arq.name)
    for arq in (av / "documentos").glob("*.csv"):
        copiar(arq, SAIDA / "avaliacao" / "documentos" / arq.name)
    g3_por_configuracao().to_csv(SAIDA / "avaliacao" / "revisao_por_configuracao.csv", index=False)
    copiar(EXPERIMENTOS / "pipeline" / "MATRIZ-GUARDRAILS.md", SAIDA / "avaliacao" / "matriz_guardrails.md")
    copiar(EXPERIMENTOS / "pipeline" / "injecao" / "resumo.csv", SAIDA / "injecao" / "resumo.csv")
    (SAIDA / "avaliacao" / "prompt_unico_x_sistema.json").write_text(json.dumps(c0_x_sistema(), indent=1))
    (SAIDA / "piloto").mkdir()
    rodadas, decisao = rodadas_do_piloto()
    rodadas.to_csv(SAIDA / "piloto" / "rodadas.csv", index=False)
    (SAIDA / "piloto" / "decisao.json").write_text(json.dumps(decisao, indent=1))
    aud = EXPERIMENTOS / "auditoria" / "auditoria.json"
    if aud.exists():
        copiar(aud, SAIDA / "auditoria" / "auditoria.json")
    else:
        print("auditoria: falta auditoria/auditoria.json na pasta dos experimentos (ver reproducao/auditoria/README.md)")
    print(f"resultados em {SAIDA.relative_to(RAIZ)}/:", sorted(str(p.relative_to(SAIDA)) for p in SAIDA.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
