"""Confere cada resultado contra o seu lote: mesmos IDs, mesma ordem, JSON válido."""
import json, re, sys
from pathlib import Path
AQUI = Path(__file__).resolve().parent
def ids_lote(n):
    return re.findall(r'"id": "([^"]+)"', (AQUI/"lotes"/f"lote_{n:02d}.txt").read_text().split("ITENS:")[-1])
for modelo in ["claude","chatgpt","gemini"]:
    for f in sorted((AQUI/"resultados"/modelo).glob("lote_*.json")):
        n = int(f.stem.split("_")[1])
        try:
            j = json.loads(f.read_text())
        except Exception as e:
            print(f"{modelo} lote {n:02d}: JSON INVÁLIDO ({e})"); continue
        esp, obt = ids_lote(n), [x["id"] for x in j]
        ok = esp == obt
        print(f"{modelo} lote {n:02d}: {'OK' if ok else 'DIVERGE'} ({len(obt)}/{len(esp)})" + ("" if ok else f" faltando={set(esp)-set(obt)} sobrando={set(obt)-set(esp)}"))
# Relote LLIS em 5 (ChatGPT e Gemini): lotes_llis5/lote_LNN.txt -> resultados/{modelo}_llis5/lote_LNN.json
# Retradução LLIS integral (T3, 3 modelos): lotes_integral/lote_INN.txt -> resultados/{modelo}_integral/lote_INN.json
for sufixo, pasta_lotes, modelos in [("llis5", "lotes_llis5", ["chatgpt","gemini"]),
                                     ("integral", "lotes_integral", ["claude","chatgpt","gemini"])]:
  for modelo in modelos:
    for f in sorted((AQUI/"resultados"/f"{modelo}_{sufixo}").glob("lote_*.json")):
        try:
            j = json.loads(f.read_text())
        except Exception as e:
            print(f"{modelo}_{sufixo} {f.stem}: JSON INVÁLIDO ({e})"); continue
        lote = AQUI/pasta_lotes/f"{f.stem}.txt"
        esp = re.findall(r'"id": "([^"]+)"', lote.read_text().split("ITENS:")[-1])
        obt = [x["id"] for x in j]
        ok = esp == obt
        print(f"{modelo}_{sufixo} {f.stem}: {'OK' if ok else 'DIVERGE'} ({len(obt)}/{len(esp)})" + ("" if ok else f" faltando={set(esp)-set(obt)} sobrando={set(obt)-set(esp)}"))
