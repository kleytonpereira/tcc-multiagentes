"""Calcula os números da auditoria humana (Tabela 9 e Seção 5.3 do TCC), só agregados.

Lê a planilha julgada (aba julgamento) e a chave do sorteio e grava auditoria/auditoria.json na pasta
dos experimentos. Nenhum texto dos relatórios sai daqui: só contagens, proporções, intervalos e a
matriz da classe.

Desfechos, como no plano de análise registrado antes do julgamento:
- principal: causa = sim, em k/100, com intervalo de confiança de 95% de Wilson;
- escopo e risco único, entre os itens com causa = sim, e aceitos pela regra do guia (os três sim);
- não aceitos, pelo primeiro critério que reprovou;
- classe, por ajuste decidido antes do julgamento e registrado antes de abrir a classe do sistema:
  concordância entre a classe do avaliador e a do sistema nos itens com causa = sim, com Wilson e
  kappa de Cohen; separada por escopo, como exploratório.

A planilha é lida sem dependência extra (o .xlsx é um zip com XML).

Uso: TCC_EXPERIMENTOS=... uv run --no-sync python reproducao/auditoria/analisar.py [--planilha X] [--chave Y]
"""
import argparse
import csv
import json
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from tcc_pipeline.corpus import EXPERIMENTOS

PASTA = EXPERIMENTOS / "auditoria"
QUADRO = EXPERIMENTOS / "pipeline" / "avaliacao" / "riscos" / "en_C2_e5_logreg.jsonl"
C1, C2, C3, CL = "c1_evento_incerto_com_causa", "c2_desenvolvimento_de_software", "c3_risco_unico", "classe_humana"
LETRA = {"Product Engineering": "A", "Development Environment": "B", "Program Constraints": "C"}
# Observações do avaliador, por tema (leitura usada no texto, Seção 5.3), pelo número da linha da planilha.
TEMAS = {26: "trecho não sustenta o enunciado, ou só em parte", 32: "trecho não sustenta o enunciado, ou só em parte",
         50: "trecho não sustenta o enunciado, ou só em parte", 97: "trecho não sustenta o enunciado, ou só em parte",
         8: "risco descrito de outro jeito", 12: "risco descrito de outro jeito", 16: "risco descrito de outro jeito",
         18: "dúvida sobre a classe", 33: "dúvida sobre a classe", 27: "recomendação, e não risco",
         46: "dúvida entre risco e prática correta"}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def ler_planilha(caminho, aba="julgamento"):
    z = zipfile.ZipFile(caminho)
    compart = []
    if "xl/sharedStrings.xml" in z.namelist():
        compart = ["".join(t.text or "" for t in si.iter(NS + "t"))
                   for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(NS + "si")]
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    folha = next(s for s in ET.fromstring(z.read("xl/workbook.xml")).iter(NS + "sheet") if s.get("name") == aba)
    alvo = rels[folha.get(RNS + "id")].lstrip("/")
    alvo = alvo if alvo.startswith("xl/") else "xl/" + alvo
    linhas = {}
    for c in ET.fromstring(z.read(alvo)).iter(NS + "c"):
        ref = c.get("r")
        col = re.match(r"[A-Z]+", ref).group()
        v, inl = c.find(NS + "v"), c.find(NS + "is")
        val = None
        if v is not None:
            val = compart[int(v.text)] if c.get("t") == "s" else v.text
        elif inl is not None:
            val = "".join(t.text or "" for t in inl.iter(NS + "t"))
        if val is not None and str(val).strip():
            linhas.setdefault(int(ref[len(col):]), {})[col] = str(val).strip()
    cab = linhas[1]
    itens = []
    for r in sorted(k for k in linhas if k > 1):
        d = {cab[k]: v for k, v in linhas[r].items() if k in cab}
        d["n"] = int(float(d["n"]))
        for k in (C1, C2, C3, CL):
            d[k] = (d.get(k) or "").upper() or None
        itens.append(d)
    return itens


def wilson(k, n, z=1.959964):
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    margem = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centro - margem, 4), round(centro + margem, 4)]


def kappa(pares):
    n = len(pares)
    po = sum(h == s for h, s in pares) / n
    ch, cs = Counter(h for h, _ in pares), Counter(s for _, s in pares)
    pe = sum(ch[c] * cs[c] for c in "ABC") / n ** 2
    return round((po - pe) / (1 - pe), 4)


def concordancia(itens, sistema):
    pares = [(i[CL], sistema[i["n"]]) for i in itens]
    k = sum(h == s for h, s in pares)
    return dict(concordam=k, itens=len(pares), ic95_wilson=wilson(k, len(pares)), kappa_cohen=kappa(pares),
                matriz={h: {s: sum(1 for x, y in pares if x == h and y == s) for s in "ABC"} for h in "ABC"})


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--planilha", default=str(PASTA / "julgamento_devolvido.xlsx"))
    p.add_argument("--chave", default=str(PASTA / "chave_NAO_ABRIR.csv"))
    p.add_argument("--saida", default=str(PASTA / "auditoria.json"))
    args = p.parse_args()

    itens = ler_planilha(args.planilha)
    assert [i["n"] for i in itens] == list(range(1, 101)), "a planilha precisa ter as linhas 1 a 100, em ordem"
    faltam = [i["n"] for i in itens if any(i[k] not in ("S", "N") for k in (C1, C2, C3))]
    assert not faltam, f"linhas sem S ou N nos três critérios: {faltam}"
    with open(args.chave, encoding="utf-8") as f:
        chave = {int(r["n"]): r for r in csv.DictReader(f)}
    sistema = {n: LETRA[r["classe"]] for n, r in chave.items()}
    with QUADRO.open(encoding="utf-8") as f:
        quadro = [json.loads(linha) for linha in f]

    causa = [i for i in itens if i[C1] == "S"]
    assert all(i[CL] in ("A", "B", "C") for i in causa), "item com causa = sim sem classe do avaliador"
    escopo = sum(i[C2] == "S" for i in causa)
    unico = sum(i[C3] == "S" for i in causa)
    aceitos = [i for i in itens if i[C1] == i[C2] == i[C3] == "S"]
    motivo = Counter("causa" if i[C1] != "S" else "escopo" if i[C2] != "S" else "risco_unico"
                     for i in itens if i not in aceitos)
    observados = {i["n"] for i in itens if i.get("observacao")}
    assert observados == set(TEMAS), f"observações sem tema ou tema sem observação: {observados ^ set(TEMAS)}"

    resultado = dict(
        quadro=dict(saida="sistema completo, caminho em inglês, e5 no Analista", riscos=len(quadro),
                    relatorios=len({r["documento"] for r in quadro})),
        amostra=dict(itens=len(itens), relatorios=len({r["documento"] for r in chave.values()}),
                     sementes=[2026112601, 2026112602], avaliadores=1),
        criterios=dict(
            causa=dict(sim=len(causa), itens=len(itens), ic95_wilson=wilson(len(causa), len(itens))),
            escopo_entre_causa=dict(sim=escopo, itens=len(causa)),
            risco_unico_entre_causa=dict(sim=unico, itens=len(causa)),
            aceitos=dict(sim=len(aceitos), itens=len(itens))),
        rejeitados=dict(total=len(itens) - len(aceitos), no_escopo=motivo["escopo"], na_causa=motivo["causa"],
                        no_risco_unico=motivo["risco_unico"],
                        na_causa_e_fora_do_escopo=sum(1 for i in itens if i[C1] == "N" and i[C2] == "N")),
        classe=dict(causa_sim=concordancia(causa, sistema),
                    escopo_sim=concordancia([i for i in causa if i[C2] == "S"], sistema),
                    escopo_nao=concordancia([i for i in causa if i[C2] == "N"], sistema),
                    legenda=dict(A="Engenharia de Produto", B="Ambiente de Desenvolvimento", C="Restrições de Programa")),
        observacoes=dict(itens=len(observados), por_tema=dict(Counter(TEMAS[n] for n in sorted(observados)))),
    )
    Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
    Path(args.saida).write_text(json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    c = resultado["criterios"]
    print(f"causa {c['causa']['sim']}/100; escopo {c['escopo_entre_causa']['sim']}/{c['escopo_entre_causa']['itens']}; "
          f"aceitos {c['aceitos']['sim']}/100; classe {resultado['classe']['causa_sim']['concordam']}/"
          f"{resultado['classe']['causa_sim']['itens']} (kappa {resultado['classe']['causa_sim']['kappa_cohen']})")
    print(f"gravado em {args.saida}")


if __name__ == "__main__":
    main()
