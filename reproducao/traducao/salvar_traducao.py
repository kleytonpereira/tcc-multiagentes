"""Grava a resposta bruta de um chat para a retradução integral (T3, passo B).

Uso: salvar_traducao.py <modelo> <INN> <arquivo_bruto>
  modelo: claude | chatgpt | gemini
  INN:    I01, I02, ... (lote em lotes_integral/)
  arquivo_bruto: texto como veio do chat (JSON de {"id","pt"}; no Claude pode vir com aspas tipográficas)

Valida que os IDs são exatamente os do lote, na mesma ordem. Grava
resultados/<modelo>_integral/lote_<INN>.json (lista de {"id","pt"}) e uma cópia do bruto em
resultados/<modelo>_integral/brutas/lote_<INN>.txt. Não sobrescreve sem --force.
"""
import json, re, sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
LINHA_TIPO = re.compile(r'^\s*\{“id”:\s*“([^”]+)”,\s*“pt”:\s*“(.*)”\}\s*,?\s*$')


def ler(texto):
    try:
        i, f = texto.index("["), texto.rindex("]")
        return json.loads(texto[i:f + 1])
    except Exception:
        pass
    itens = []
    for l in texto.splitlines():
        m = LINHA_TIPO.match(l)
        if m:
            pt = m.group(2).replace("“", '"').replace("”", '"')
            itens.append({"id": m.group(1), "pt": pt})
            continue
        l = l.strip().rstrip(",")
        if l.startswith("{"):
            itens.append(json.loads(l))
    return itens


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    modelo, inn, arq = sys.argv[1:4]
    force = "--force" in sys.argv
    lote = AQUI / "lotes_integral" / f"lote_{inn}.txt"
    esperado = re.findall(r'"id": "([^"]+)"', lote.read_text(encoding="utf-8").split("ITENS:")[-1])
    bruto = Path(arq).read_text(encoding="utf-8")
    itens = ler(bruto)
    obtido = [x["id"] for x in itens]
    if obtido != esperado:
        sys.exit(f"IDs divergem: esperado {esperado}, obtido {obtido}")
    vazios = [x["id"] for x in itens if not str(x.get("pt", "")).strip()]
    if vazios:
        sys.exit(f"pt vazio em {vazios}")
    pasta = AQUI / "resultados" / f"{modelo}_integral"
    (pasta / "brutas").mkdir(parents=True, exist_ok=True)
    saida = pasta / f"lote_{inn}.json"
    if saida.exists() and not force:
        sys.exit(f"{saida.name} já existe (use --force)")
    saida.write_text(json.dumps([{"id": x["id"], "pt": x["pt"]} for x in itens], ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    (pasta / "brutas" / f"lote_{inn}.txt").write_text(bruto, encoding="utf-8")
    print(f"{modelo} {inn}: {len(itens)} itens")


if __name__ == "__main__":
    main()
