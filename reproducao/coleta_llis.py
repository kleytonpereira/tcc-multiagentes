"""Coleta as licoes aprendidas do NASA LLIS via API publica.

Fonte: https://llis.nasa.gov  — obra do governo federal dos EUA, nao protegida por
copyright nos EUA; a NASA pede atribuicao. NAO usar mirrors do GitHub (sem licenca).

Separa tres coisas:
  (a) tudo              -> llis_bruto.csv
  (b) itens curtos de gestao de projeto, candidatos diretos a corpus
  (c) relatorios longos, candidatos a INSUMO do no extrator
"""
import json, re, time, html, urllib.request
import pandas as pd

API = "https://llis.nasa.gov/llis/lesson/_search"
OUT = str(__import__("pathlib").Path(__file__).resolve().parent / "datasets-sei")

TERMOS_GP = ["schedule","requirements","contractor","subcontractor","staffing","budget",
             "cost","management","communication","training","personnel","procurement",
             "configuration management","documentation","review","stakeholder","planning",
             "estimate","integration","test plan","interface","supplier","delay"]

def busca(frm, size=100):
    req = urllib.request.Request(API, method="POST",
        data=json.dumps({"size": size, "from": frm, "query": {"match_all": {}}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())

def limpa(t):
    if not t or str(t).strip().lower() in ("none", "nan"):
        return ""
    t = html.unescape(str(t))
    t = re.sub(r"<[^>]+>", " ", t)
    t = t.replace("•", " ").replace("&bull;", " ")
    return re.sub(r"\s+", " ", t).strip()

# ───────────────────────────────── coleta paginada
d0 = busca(0, 1)
total = d0["hits"]["total"]
total = total.get("value") if isinstance(total, dict) else total
print(f"total de licoes no LLIS: {total}")

regs, frm = [], 0
while frm < total:
    try:
        h = busca(frm)["hits"]["hits"]
    except Exception as e:
        print(f"  falha em from={frm}: {e}"); break
    if not h: break
    for x in h:
        s = x.get("_source", {})
        regs.append(dict(
            id=limpa(s.get("lesson_number") or s.get("documentid")),
            titulo=limpa(s.get("title")),
            licao=limpa(s.get("lesson")),
            evento=limpa(s.get("description_event") or s.get("drivingEvent")),
            recomendacao=limpa(s.get("recommendation")),
            organizacao=limpa(s.get("organization")),
            data=limpa(s.get("lessonDate") or s.get("lesson_date")),
        ))
    frm += len(h)
    print(f"  {frm}/{total}", flush=True)
    time.sleep(0.4)          # cortesia com o servidor

df = pd.DataFrame(regs).drop_duplicates(subset="licao")
df = df[df["licao"].str.len() > 0].reset_index(drop=True)
df["n_pal"] = df["licao"].str.split().str.len()
df.to_csv(f"{OUT}/llis_bruto.csv", index=False)
print(f"\ncoletadas {len(df)} licoes com texto -> llis_bruto.csv")

# ───────────────────────────────── relevancia para gestao de projeto
pat = re.compile("|".join(re.escape(t) for t in TERMOS_GP), re.I)
df["n_termos"] = df["licao"].map(lambda t: len(set(m.group(0).lower() for m in pat.finditer(t))))
df["gp"] = df["n_termos"] >= 1

curtos = df[(df["gp"]) & (df["n_pal"].between(8, 45))].copy()
longos  = df[(df["gp"]) & (df["n_pal"] > 120)].copy()

curtos[["id","titulo","licao","n_pal","n_termos"]].to_csv(f"{OUT}/llis_curtos_gp.csv", index=False)
longos[["id","titulo","licao","evento","recomendacao","n_pal"]].to_csv(f"{OUT}/llis_longos_extrator.csv", index=False)

print(f"\n{'faixa':<44}{'n':>6}")
print(f"{'total com texto':<44}{len(df):>6}")
print(f"{'com termo de gestao de projeto':<44}{int(df['gp'].sum()):>6}")
print(f"{'CURTOS 8-45 palavras (corpus direto)':<44}{len(curtos):>6}")
print(f"{'LONGOS >120 palavras (insumo do extrator)':<44}{len(longos):>6}")
print(f"\ncurtos: media {curtos['n_pal'].mean():.1f} | mediana {curtos['n_pal'].median():.0f} palavras")
print("\n--- amostra dos curtos ---")
for t in curtos.sort_values("n_termos", ascending=False)["licao"].head(8):
    print(f"  • {t[:150]}")
