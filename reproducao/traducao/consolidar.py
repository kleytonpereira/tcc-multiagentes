"""Consolida as traduções dos três modelos, escolhe por MBR com COMET-22
e mede a qualidade com CometKiwi (sem referência), por fonte.

Uso: python consolidar.py  (requer o venv tcc-comet com unbabel-comet)
"""
import csv
import json
import random
import statistics
from pathlib import Path

RAIZ = Path(__file__).parent
MODELOS = ["claude", "chatgpt", "gemini"]
LOTES_LLIS = range(20, 31)  # lotes de 25 LLIS substituídos pelo relote em 5
# Dado pessoal removido das traduções (decisão de 18/10/2026, ver README §5).
# As respostas brutas em resultados/ ficam como foram devolvidas.
ANONIMIZAR = {"R579": "donald sweeney "}


def carregar_json(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def montar_candidatos():
    """rid -> {modelo: pt}, com o relote LLIS5 no lugar dos lotes 20–30."""
    cand = {}
    for m in MODELOS:
        pasta = RAIZ / "resultados" / m
        for arq in sorted(pasta.glob("lote_*.json")):
            n = int(arq.stem.split("_")[1])
            if m != "claude" and n in LOTES_LLIS:
                continue
            for item in carregar_json(arq):
                cand.setdefault(item["id"], {})[m] = item["pt"]
    for m in ["chatgpt", "gemini"]:
        pasta = RAIZ / "resultados" / f"{m}_llis5"
        for arq in sorted(pasta.glob("lote_L*.json")):
            for item in carregar_json(arq):
                cand.setdefault(item["id"], {})[m] = item["pt"]
    # T3: itens LLIS retraduzidos com texto integral (preparar_integral.py) substituem os truncados
    ordem = RAIZ / "lotes_integral" / "ordem.csv"
    if ordem.exists():
        with open(ordem, encoding="utf-8") as f:
            alvo = {r["rid"] for r in csv.DictReader(f)}
        for rid in alvo:
            cand.pop(rid, None)
        for m in MODELOS:
            for arq in sorted((RAIZ / "resultados" / f"{m}_integral").glob("lote_I*.json")):
                for item in carregar_json(arq):
                    if item["id"] in alvo:
                        cand.setdefault(item["id"], {})[m] = item["pt"]
        falta = sorted(r for r in alvo if len(cand.get(r, {})) < len(MODELOS))
        if falta:
            raise SystemExit(f"Retradução integral incompleta: {len(falta)} itens sem os 3 modelos, ex.: {falta[:10]}")
    for rid, nome in ANONIMIZAR.items():
        for m in cand.get(rid, {}):
            cand[rid][m] = cand[rid][m].replace(nome, "", 1)
    return cand


def ler_itens():
    with open(RAIZ / "itens.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mbr(cand_por_rid, itens):
    """Para cada rid, escolhe o candidato com maior média de COMET-22
    contra os demais candidatos (pseudo-referências)."""
    from comet import download_model, load_from_checkpoint

    modelo = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    en = {r["rid"]: r["en"] for r in itens}
    pares, meta = [], []
    for rid, c in cand_por_rid.items():
        if len(c) < 2:
            continue
        for m_hyp, hyp in c.items():
            for m_ref, ref in c.items():
                if m_hyp == m_ref:
                    continue
                pares.append({"src": en[rid], "mt": hyp, "ref": ref})
                meta.append((rid, m_hyp))
    print(f"MBR: {len(pares)} pares")
    scores = modelo.predict(pares, batch_size=16, gpus=1).scores
    acc = {}
    for (rid, m_hyp), s in zip(meta, scores):
        acc.setdefault((rid, m_hyp), []).append(s)
    escolha = {}
    for rid, c in cand_por_rid.items():
        if len(c) < 2:
            # Um único candidato (ex.: R2998, sem saída do Gemini): usa o disponível
            m = next(iter(c))
            escolha[rid] = (m, c[m], None)
            continue
        medias = {m: statistics.mean(acc[(rid, m)]) for m in c}
        m_best = max(medias, key=medias.get)
        escolha[rid] = (m_best, c[m_best], medias[m_best])
    del modelo
    return escolha


def medir_kiwi(escolha, itens):
    from comet import download_model, load_from_checkpoint

    kiwi = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
    en = {r["rid"]: r["en"] for r in itens}
    dados = [{"src": en[rid], "mt": pt} for rid, (_, pt, _) in escolha.items()]
    s = kiwi.predict(dados, batch_size=16, gpus=1).scores
    return dict(zip(escolha.keys(), s))


def ic_bootstrap(valores, n=1000, seed=42):
    rnd = random.Random(seed)
    medias = sorted(
        statistics.mean(rnd.choices(valores, k=len(valores))) for _ in range(n)
    )
    return medias[int(0.025 * n)], medias[int(0.975 * n)]


def resumir(linhas):
    relatorio = []
    for fonte in sorted({l["fonte"] for l in linhas}) + ["TOTAL"]:
        sub = [l for l in linhas if fonte == "TOTAL" or l["fonte"] == fonte]
        vals = [l["kiwi"] for l in sub]
        cauda = sorted(vals)[int(0.1 * len(vals))]
        lo, hi = ic_bootstrap(vals)
        vitorias = {m: sum(1 for l in sub if l["modelo"] == m) for m in MODELOS}
        relatorio.append({
            "fonte": fonte,
            "n": len(vals),
            "media": round(statistics.mean(vals), 4),
            "ic95": f"[{lo:.4f}, {hi:.4f}]",
            "p10": round(cauda, 4),
            **{f"vitorias_{m}": vitorias[m] for m in MODELOS},
        })
    return relatorio


def main():
    itens = ler_itens()
    cand = montar_candidatos()
    faltando = [r["rid"] for r in itens if r["rid"] not in cand]
    print(f"itens: {len(itens)}  candidatos: {len(cand)}  sem tradução: {len(faltando)}")
    cand = {rid: c for rid, c in cand.items() if rid in {r["rid"] for r in itens}}
    escolha = mbr(cand, itens)
    kiwi = medir_kiwi(escolha, itens)
    en = {r["rid"]: r for r in itens}
    linhas = []
    for rid, (m, pt, _) in escolha.items():
        linhas.append({
            "rid": rid,
            "fonte": en[rid]["fonte"],
            "en": en[rid]["en"],
            "pt": pt,
            "modelo": m,
            "kiwi": kiwi[rid],
        })
    saida = RAIZ / "traducao_final.csv"
    with open(saida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    rel = resumir(linhas)
    with open(RAIZ / "qualidade_por_fonte.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rel[0].keys()))
        w.writeheader()
        w.writerows(rel)
    for r in rel:
        print(r)
    print("salvo:", saida)


if __name__ == "__main__":
    main()
