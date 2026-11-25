"""Roda o prompt de FILTRO + ROTULAGEM nos três LLMs do ensemble.

Chaves vêm de variáveis de ambiente (ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY). Se existir ~/.config/tcc/llm.env, ele é carregado antes
(arquivo fora do vault e fora do git). Nenhuma chave é impressa ou gravada.

Cada chamada é gravada crua em JSONL (Baltes et al., 2025: logs brutos
arquivados, snapshot do modelo, parâmetros e data). A execução é retomável:
itens já respondidos sem erro são pulados.

Exemplos:
  python rotular_llm.py --estimar --configs F1O1,F1O2,F2O1,F2O2 --versoes 3
  python rotular_llm.py --config F1O1 --limite 3            # teste de fumaça
  python rotular_llm.py --config F1O1                       # 224 itens x 3 modelos
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "prompts"))
import prompt_builder as pb  # noqa: E402

DADOS = AQUI / "datasets-sei" / "sei_garcia_230.csv"
SAIDA = AQUI / "calibracao"
ENV_FILE = Path.home() / ".config" / "tcc" / "llm.env"

# --------------------------------------------------------------------------
# Modelos. Snapshot efetivo é lido da resposta e gravado no log.
# Preços em US$ por 1M tokens, consultados em 16/10/2026 nas páginas oficiais:
#   docs.claude.com (tabela do SDK), developers.openai.com/api/docs/pricing,
#   ai.google.dev/gemini-api/docs/pricing
# --------------------------------------------------------------------------
MODELOS = {
    "claude": {
        "id": "claude-sonnet-5-5",
        "env": "ANTHROPIC_API_KEY",
        # entrada, leitura de cache, escrita de cache (5 min = 1,25x), saída
        "preco": {"in": 2.00, "cache_read": 0.20, "cache_write": 2.50, "out": 10.00},
        "nota": "thinking between_tools = sem raciocínio estendido; temperatura não configurável (400)",
    },
    "openai": {
        "id": "gpt-6-sol",
        "env": "OPENAI_API_KEY",
        "preco": {"in": 2.00, "cache_read": 0.20, "cache_write": 2.00, "out": 10.00},
        "nota": "reasoning.effort = none; temperature 0",
    },
    "gemini": {
        "id": "gemini-3.6-flash",
        "env": "GEMINI_API_KEY",
        "preco": {"in": 0.75, "cache_read": 0.075, "cache_write": 0.75, "out": 3.75},
        "nota": "thinking_level = minimal (menor nível documentado; não garante zero); temperature 0",
    },
}
MAX_TOKENS = 256
SEED = 42


def carregar_env():
    if ENV_FILE.exists():
        from dotenv import load_dotenv
        load_dotenv(ENV_FILE, override=False)


def carregar_itens(limite: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(DADOS).reset_index().rename(columns={"index": "id", "Risks": "texto"})
    df = df[~df["id"].isin(pb.IDS_EXEMPLOS)][["id", "texto", "classe", "elemento", "Study"]]
    return df.head(limite) if limite else df


# --------------------------------------------------------------------------
# Chamadas
# --------------------------------------------------------------------------
def chamar_claude(cli, modelo, system, user, schema):
    r = cli.messages.create(
        model=modelo,
        max_tokens=MAX_TOKENS,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        thinking={"type": "between_tools"},
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}},
    )
    texto = "".join(b.text for b in r.content if b.type == "text")
    u = r.usage
    uso = {"in": u.input_tokens, "cache_read": u.cache_read_input_tokens or 0,
           "cache_write": u.cache_creation_input_tokens or 0, "out": u.output_tokens}
    return texto, uso, r.model, r.stop_reason


def chamar_openai(cli, modelo, system, user, schema, cache_key):
    r = cli.responses.create(
        model=modelo,
        instructions=system,
        input=user,
        reasoning={"effort": "none"},
        temperature=0,
        max_output_tokens=MAX_TOKENS,
        store=False,
        prompt_cache_key=cache_key,
        text={"format": {"type": "json_schema", "name": "rotulo_sei", "schema": schema, "strict": True}},
    )
    u = r.usage
    cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
    reasoning = getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", 0) or 0
    uso = {"in": u.input_tokens - cached, "cache_read": cached, "cache_write": 0,
           "out": u.output_tokens, "reasoning": reasoning}
    return r.output_text, uso, r.model, r.status


def chamar_gemini(cli, modelo, system, user, schema):
    from google.genai import types
    r = cli.models.generate_content(
        model=modelo,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            seed=SEED,
            max_output_tokens=MAX_TOKENS,
            response_mime_type="application/json",
            response_json_schema=schema,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),
        ),
    )
    m = r.usage_metadata
    cached = m.cached_content_token_count or 0
    uso = {"in": (m.prompt_token_count or 0) - cached, "cache_read": cached, "cache_write": 0,
           "out": (m.candidates_token_count or 0) + (m.thoughts_token_count or 0),
           "reasoning": m.thoughts_token_count or 0}
    fim = r.candidates[0].finish_reason if r.candidates else None
    return r.text or "", uso, r.model_version, str(fim)


def cliente(provedor):
    if provedor == "claude":
        import anthropic
        return anthropic.Anthropic(max_retries=6)
    if provedor == "openai":
        import openai
        return openai.OpenAI(max_retries=6)
    from google import genai
    from google.genai import types
    return genai.Client(http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=6)))


def validar(texto: str, ordem: list[str]) -> tuple[dict | None, str | None, bool]:
    """Devolve (json, erro, chave_decisao_primeiro)."""
    try:
        d = json.loads(texto)
    except Exception as e:  # noqa: BLE001
        return None, f"json invalido: {e}", False
    primeiro = bool(d) and list(d)[0] == "incluir"  # json.loads preserva a ordem do texto
    if list(d) != ["incluir", "motivo_exclusao", "multiplos_riscos", "classe", "elemento"]:
        return d, f"chaves fora do esquema: {list(d)}", primeiro
    if d["classe"] not in ordem or d["elemento"] not in pb.elementos_na_ordem(ordem):
        return d, "rotulo fora do conjunto", primeiro
    return d, None, primeiro


def rodar(provedor, cfg_id, versao, itens, concorrencia):
    formato, ordem_id = cfg_id[:2], cfg_id[2:]
    ordem = pb.ORDENS[ordem_id]
    system = pb.system_prompt(formato, ordem_id)
    schema = pb.schema_json(ordem)
    modelo = MODELOS[provedor]["id"]
    pasta = SAIDA / f"{versao}_{cfg_id}"
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / f"{provedor}.jsonl"

    feitos = set()
    if arq.exists():
        for linha in arq.read_text(encoding="utf-8").splitlines():
            rec = json.loads(linha)
            if rec.get("erro") is None:
                feitos.add(rec["id"])
    pendentes = itens[~itens["id"].isin(feitos)]
    print(f"[{provedor}:{modelo}] {versao} {cfg_id}: {len(feitos)} feitos, {len(pendentes)} pendentes", flush=True)
    if pendentes.empty:
        return

    cli = cliente(provedor)
    trava = threading.Lock()

    def um(row):
        user = pb.user_message(formato, row.texto)
        t0 = time.time()
        rec = {"id": int(row.id), "texto": row.texto, "gold_classe": row.classe,
               "gold_elemento": row.elemento, "estudo": row.Study, "provedor": provedor,
               "modelo_pedido": modelo, "versao": versao, "formato": formato, "ordem": ordem_id,
               "params": {"max_tokens": MAX_TOKENS, "nota": MODELOS[provedor]["nota"]},
               "data_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        for tentativa in range(2):  # 1 nova tentativa se o JSON vier inválido
            try:
                if provedor == "claude":
                    texto, uso, snap, fim = chamar_claude(cli, modelo, system, user, schema)
                elif provedor == "openai":
                    texto, uso, snap, fim = chamar_openai(cli, modelo, system, user, schema, f"tcc-{versao}-{cfg_id}")
                else:
                    texto, uso, snap, fim = chamar_gemini(cli, modelo, system, user, schema)
                d, erro, primeiro = validar(texto, ordem)
                rec.update(resposta_bruta=texto, saida=d, erro=erro, decisao_primeiro=primeiro,
                           uso=uso, modelo_snapshot=snap, fim=fim, tentativa=tentativa)
            except Exception as e:  # noqa: BLE001
                rec.update(resposta_bruta=None, saida=None, erro=f"{type(e).__name__}: {e}"[:500])
            if rec["erro"] is None or "json" not in (rec["erro"] or ""):
                break
        rec["latencia_s"] = round(time.time() - t0, 2)
        with trava, arq.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    erros = 0
    with ThreadPoolExecutor(max_workers=concorrencia) as ex:
        futs = [ex.submit(um, row) for row in pendentes.itertuples()]
        for k, fut in enumerate(as_completed(futs), 1):
            if fut.result()["erro"]:
                erros += 1
                if erros <= 3:
                    print(f"  erro: {fut.result()['erro']}", flush=True)
            if k % 50 == 0:
                print(f"  {k}/{len(futs)}", flush=True)
    print(f"[{provedor}] concluído: {len(pendentes) - erros} ok, {erros} com erro", flush=True)


# --------------------------------------------------------------------------
# Estimativa (não chama API)
# --------------------------------------------------------------------------
def estimar(configs, n_itens, versoes_extra):
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")  # aproximação para os três (±20%)
    itens = carregar_itens()
    tok_user = sum(len(enc.encode(pb.user_message("F1", t))) for t in itens["texto"]) / len(itens)
    tok_sys = {c: len(enc.encode(pb.system_prompt(c[:2], c[2:]))) for c in configs}
    saida_tok = 45  # JSON da resposta
    print(f"Itens por configuração: {n_itens} (230 do Garcia - 6 usados como exemplo)")
    print(f"Tokens do prompt de sistema (o200k): " + ", ".join(f"{c}={t}" for c, t in tok_sys.items()))
    print(f"Tokens médios do enunciado: {tok_user:.0f}; saída estimada: {saida_tok} (+ raciocínio, se houver)\n")
    n_cfg = len(configs) + versoes_extra
    print(f"Configurações previstas: {len(configs)} (formato x ordem) + {versoes_extra} versões de ajuste = {n_cfg}")
    total_sem, total_com = 0.0, 0.0
    for p, m in MODELOS.items():
        pr = m["preco"]
        sys_t = max(tok_sys.values())
        inp = n_itens * (sys_t + tok_user)
        # sem cache: tudo a preço cheio
        sem = n_cfg * (inp * pr["in"] + n_itens * saida_tok * pr["out"]) / 1e6
        # com cache: 1 escrita por configuração, resto leitura
        com = n_cfg * ((sys_t * pr["cache_write"] + (n_itens - 1) * sys_t * pr["cache_read"]
                        + n_itens * tok_user * pr["in"] + n_itens * saida_tok * pr["out"]) / 1e6)
        # pior caso de raciocínio oculto no Gemini minimal: +200 tokens de saída por chamada
        extra = n_cfg * n_itens * 200 * pr["out"] / 1e6 if p == "gemini" else 0.0
        total_sem += sem + extra
        total_com += com + extra
        print(f"  {p:7s} {m['id']:20s} chamadas={n_cfg * n_itens:5d}  sem cache=US$ {sem + extra:6.2f}  "
              f"com cache=US$ {com + extra:6.2f}" + ("  (inclui +200 tok/chamada de raciocínio)" if extra else ""))
    print(f"\n  TOTAL chamadas={n_cfg * n_itens * len(MODELOS)}  "
          f"sem cache=US$ {total_sem:.2f}  com cache=US$ {total_com:.2f}")
    print(f"  Por configuração (3 modelos): ~US$ {total_sem / n_cfg:.2f} sem cache")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="F1O1", help="F1O1, F1O2, F2O1 ou F2O2")
    ap.add_argument("--configs", default="F1O1,F1O2,F2O1,F2O2")
    ap.add_argument("--versao", default=pb.VERSAO)
    ap.add_argument("--modelos", default="claude,openai,gemini")
    ap.add_argument("--limite", type=int)
    ap.add_argument("--concorrencia", type=int, default=4)
    ap.add_argument("--estimar", action="store_true")
    ap.add_argument("--versoes", type=int, default=2, help="(estimativa) versões de ajuste além das 4 configs")
    a = ap.parse_args()

    if a.versao != pb.VERSAO:
        sys.exit(f"prompt_builder está em {pb.VERSAO}; --versao {a.versao} não bate")
    if a.estimar:
        estimar(a.configs.split(","), len(carregar_itens()), a.versoes)
        return
    carregar_env()
    itens = carregar_itens(a.limite)
    provs = a.modelos.split(",")
    faltando = [MODELOS[p]["env"] for p in provs if not os.environ.get(MODELOS[p]["env"])]
    if faltando:
        sys.exit(f"Variáveis de ambiente ausentes: {', '.join(faltando)} (ou defina em {ENV_FILE})")
    with ThreadPoolExecutor(max_workers=len(provs)) as ex:  # provedores em paralelo
        for f in [ex.submit(rodar, p, a.config, a.versao, itens, a.concorrencia) for p in provs]:
            f.result()


if __name__ == "__main__":
    main()
