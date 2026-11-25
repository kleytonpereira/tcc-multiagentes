"""Rotulagem pelas interfaces de conversa (sem API): gera lotes para colar e importa as respostas.

Fluxo:
  1. python chat_lotes.py gerar --config F1O1            (ou --parte dev)
     -> calibracao/v1_F1O1/lotes/lote_01.txt ...  (texto a colar, um lote por conversa nova)
     -> calibracao/v1_F1O1/respostas/<modelo>_lote_01.txt  (vazios: cole a resposta aqui)
     -> calibracao/v1_F1O1/registro.csv  (preencha: nome do modelo mostrado no chat, data, ...)
  2. Cole cada lote numa conversa NOVA e temporária de cada chat; copie a resposta
     inteira para o arquivo de resposta correspondente.
  3. python chat_lotes.py importar --config F1O1
     -> calibracao/v1_F1O1/<modelo>.jsonl  (mesmo formato do rotular_llm.py)
  4. python analisar_calibracao.py v1_F1O1

IDs dos itens são opacos (R001...), sorteados uma vez e fixos entre configurações e
modelos, para que nem a ordem nem o ID revelem estudo de origem ou classe.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "prompts"))
import prompt_builder as pb  # noqa: E402
from rotular_llm import carregar_itens  # noqa: E402

CAL = AQUI / "calibracao"
CAMPOS = ["id", "incluir", "motivo_exclusao", "multiplos_riscos", "classe", "elemento"]


def ids_opacos() -> pd.DataFrame:
    arq = CAL / "ids_opacos.csv"
    if arq.exists():
        return pd.read_csv(arq)
    itens = carregar_itens()
    ordem = np.random.default_rng(7).permutation(itens["id"].to_numpy())
    df = pd.DataFrame({"id": ordem, "rid": [f"R{k:03d}" for k in range(1, len(ordem) + 1)]})
    CAL.mkdir(exist_ok=True)
    df.to_csv(arq, index=False)
    return df


def run_nome(cfg, parte):
    return f"{pb.VERSAO}_{cfg}" + ("" if parte == "todos" else f"_{parte}")


def itens_da_rodada(parte):
    from analisar_calibracao import particao
    itens = carregar_itens().merge(ids_opacos(), on="id").sort_values("rid")
    if parte != "todos":
        p = particao(itens)
        itens = itens[itens["id"].map(p) == parte]
    return itens


def gerar(cfg, parte, tamanho, modelos):
    itens = itens_da_rodada(parte)
    pasta = CAL / run_nome(cfg, parte)
    (pasta / "lotes").mkdir(parents=True, exist_ok=True)
    (pasta / "respostas").mkdir(exist_ok=True)
    n_lotes = int(np.ceil(len(itens) / tamanho))
    mapa = []
    for k, ini in enumerate(range(0, len(itens), tamanho), 1):
        lote = itens.iloc[ini:ini + tamanho]
        txt = pb.mensagem_chat(cfg[:2], cfg[2:], list(zip(lote["rid"], lote["texto"])))
        (pasta / "lotes" / f"lote_{k:02d}.txt").write_text(txt, encoding="utf-8")
        mapa += [{"lote": k, "posicao": j, "rid": r, "id": i} for j, (r, i) in enumerate(zip(lote["rid"], lote["id"]), 1)]
        for m in modelos:
            resp = pasta / "respostas" / f"{m}_lote_{k:02d}.txt"
            if not resp.exists():
                resp.touch()
    pd.DataFrame(mapa).to_csv(pasta / "mapa_lotes.csv", index=False)
    reg = pasta / "registro.csv"
    if not reg.exists():
        with reg.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["modelo", "lote", "nome_modelo_no_chat", "modo_raciocinio", "data", "chat_temporario", "observacoes"])
            for m in modelos:
                for k in range(1, n_lotes + 1):
                    w.writerow([m, k, "", "", "", "", ""])
    print(f"{pasta.name}: {len(itens)} itens em {n_lotes} lotes de até {tamanho}; "
          f"{n_lotes * len(modelos)} colagens ({len(modelos)} chats)")
    print(f"  lotes:     {pasta / 'lotes'}")
    print(f"  respostas: {pasta / 'respostas'}")
    print(f"  registro:  {reg}")


def extrair_json(texto: str):
    """Pega todo objeto {...} da resposta (com ou sem bloco de código)."""
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", texto):
        try:
            objs.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            objs.append({"_invalido": m.group(0)[:200]})
    return objs


def importar(cfg, parte):
    pasta = CAL / run_nome(cfg, parte)
    mapa = pd.read_csv(pasta / "mapa_lotes.csv")
    itens = carregar_itens().set_index("id")
    reg = pd.read_csv(pasta / "registro.csv", dtype=str).fillna("")
    ordem = pb.ORDENS[cfg[2:]]
    elementos = pb.elementos_na_ordem(ordem)
    modelos = sorted({p.name.rsplit("_lote_", 1)[0] for p in (pasta / "respostas").glob("*_lote_*.txt")})
    for m in modelos:
        recs, problemas = [], []
        for k, lote in mapa.groupby("lote"):
            resp = pasta / "respostas" / f"{m}_lote_{k:02d}.txt"
            texto = resp.read_text(encoding="utf-8") if resp.exists() else ""
            if not texto.strip():
                continue  # lote ainda não colado
            r = reg[(reg.modelo == m) & (reg.lote == str(k))]
            info = r.iloc[0].to_dict() if len(r) else {}
            por_id = {}
            for o in extrair_json(texto):
                if "_invalido" in o:
                    problemas.append(f"lote {k}: JSON inválido: {o['_invalido'][:60]}")
                elif o.get("id") in por_id:
                    problemas.append(f"lote {k}: id repetido {o.get('id')}")
                else:
                    por_id[o.get("id")] = o
            esperados = set(lote["rid"])
            extras = set(por_id) - esperados - {f"E{i}" for i in range(1, 7)}
            if extras:
                problemas.append(f"lote {k}: ids inesperados {sorted(extras)[:5]}")
            for row in lote.itertuples():
                it = itens.loc[row.id]
                o = por_id.get(row.rid)
                erro, saida = None, None
                if o is None:
                    erro = "ausente na resposta"
                elif list(o) != CAMPOS:
                    erro = f"campos fora do esquema: {list(o)}"
                elif o["classe"] not in ordem or o["elemento"] not in elementos or \
                        o["motivo_exclusao"] not in pb.MOTIVOS + [None]:
                    erro = "rotulo fora do conjunto"
                if o is not None:
                    saida = {c: o.get(c) for c in CAMPOS[1:]}
                recs.append({
                    "id": int(row.id), "rid": row.rid, "texto": it.texto, "gold_classe": it.classe,
                    "gold_elemento": it.elemento, "estudo": it.Study, "provedor": m,
                    "versao": pb.VERSAO, "formato": cfg[:2], "ordem": cfg[2:], "lote": int(k),
                    "posicao": int(row.posicao), "canal": "chat gratuito",
                    "modelo_snapshot": info.get("nome_modelo_no_chat") or None,
                    "modo_raciocinio": info.get("modo_raciocinio") or None,
                    "data_utc": info.get("data") or None, "chat_temporario": info.get("chat_temporario") or None,
                    "resposta_bruta": json.dumps(o, ensure_ascii=False) if o else None,
                    "saida": saida,
                    "erro": erro,
                    "decisao_primeiro": (list(o)[1] == "incluir") if o and len(o) > 1 else None,
                    "uso": None,
                })
        if not recs:
            print(f"{m}: nenhum lote colado ainda")
            continue
        with (pasta / f"{m}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_err = sum(r["erro"] is not None for r in recs)
        sem_reg = sorted({r["lote"] for r in recs if not r["modelo_snapshot"]})
        print(f"{m}: {len(recs)} itens importados, {len(recs) - n_err} válidos, {n_err} com erro")
        for p in problemas[:10]:
            print(f"   ! {p}")
        if sem_reg:
            print(f"   ! registro.csv sem nome do modelo nos lotes {sem_reg}")


SIGLAS = {"PE": pb.PE, "DE": pb.DE, "PC": pb.PC}

# Condições observadas em 16/10/2026 (UI de cada chat), usadas para preencher registro.csv
CONDICOES = {
    "claude": ("Claude Opus 5.5 (claude.ai)", "esforço Médio, raciocínio adaptativo (resumo visível)",
               "sim (modo anônimo)", "enviado via Claude in Chrome; lote entregue como anexo 'PASTED'"),
    "chatgpt": ("ChatGPT plano Gratuito (nome do modelo não exibido na UI)",
                "padrão, botão 'Pensar' desligado; sem raciocínio visível",
                "sim (Chat temporário — a UI avisa que pode usar memória/instruções personalizadas)",
                "enviado via Claude in Chrome; lote inline ou como anexo 'Texto colado', conforme a UI"),
    "gemini": ("Gemini, modo 'Pro' (perfil exibe plano Plus)", "Pro, raciocínio interno (minutos por lote)",
               "sim (Conversa momentânea)", "enviado via Claude in Chrome; texto inline (execCommand insertText)"),
}


def preencher_registro(cfg, parte, data="2026-10-16"):
    pasta = CAL / run_nome(cfg, parte)
    reg = pd.read_csv(pasta / "registro.csv", dtype=str).fillna("")
    for i, row in reg.iterrows():
        resp = pasta / "respostas" / f"{row.modelo}_lote_{int(row.lote):02d}.txt"
        if row.nome_modelo_no_chat or not resp.exists() or not resp.read_text().strip():
            continue
        nome, modo, temp, obs = CONDICOES[row.modelo]
        reg.loc[i, ["nome_modelo_no_chat", "modo_raciocinio", "data", "chat_temporario", "observacoes"]] = \
            [nome, modo, data, temp, obs]
    reg.to_csv(pasta / "registro.csv", index=False)
    print(f"{pasta.name}: registro atualizado")


def salvar_compacto(cfg, parte, modelo, lote, compacto):
    """Grava a resposta de um lote a partir do formato compacto extraído do navegador.

    Formato: 'R001|1||0|DE|Work Environment;R002|...' = id|incluir|motivo|multiplos|classe|elemento.
    A ordem das chaves e a validade do JSON foram conferidas no navegador antes da compactação;
    aqui as linhas são reconstruídas com a mesma ordem de chaves (só o espaçamento pode diferir).
    """
    linhas = []
    for reg in compacto.strip().strip(";").split(";"):
        rid, inc, mot, multi, cl, el = reg.split("|")
        linhas.append(json.dumps({"id": rid, "incluir": inc == "1", "motivo_exclusao": mot or None,
                                  "multiplos_riscos": multi == "1", "classe": SIGLAS.get(cl, cl),
                                  "elemento": el}, ensure_ascii=False))
    arq = CAL / run_nome(cfg, parte) / "respostas" / f"{modelo}_lote_{lote:02d}.txt"
    arq.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"{arq.name}: {len(linhas)} linhas")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("acao", choices=["gerar", "importar", "salvar", "registro"])
    ap.add_argument("--modelo")
    ap.add_argument("--lote", type=int)
    ap.add_argument("--compacto", help="(salvar) saída compacta extraída do navegador")
    ap.add_argument("--config", default="F1O1")
    ap.add_argument("--parte", default="todos", choices=["todos", "dev", "reserva"])
    ap.add_argument("--tamanho", type=int, default=32)
    ap.add_argument("--modelos", default="claude,chatgpt,gemini")
    a = ap.parse_args()
    if a.acao == "gerar":
        gerar(a.config, a.parte, a.tamanho, a.modelos.split(","))
    elif a.acao == "registro":
        preencher_registro(a.config, a.parte)
    elif a.acao == "salvar":
        salvar_compacto(a.config, a.parte, a.modelo, a.lote, a.compacto)
    else:
        importar(a.config, a.parte)


if __name__ == "__main__":
    main()
