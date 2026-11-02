"""As duas saidas de uma execucao: JSON com tudo, para a avaliacao, e Markdown para uma pessoa ler."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .analista.base import CLASSES
from .esquema import EstadoPipeline

CLASSE_PT = {"Product Engineering": "Engenharia de Produto", "Development Environment": "Ambiente de Desenvolvimento",
             "Program Constraints": "Restrições de Programa"}
MOTIVO_PT = {"confianca_baixa": "confiança abaixo do limiar", "motor_sem_limiar": "motor sem limiar confiável",
             "fora_do_perfil": "texto muito diferente do treino", "conflito_de_classe": "conflito de classe entre riscos fundidos",
             "possivel_duplicata": "possível duplicata", "sustentacao_fraca": "trecho pode não sustentar o enunciado"}
REGRA_PT = {"texto_vazio": "texto vazio", "tamanho_maximo": "acima do tamanho máximo", "lista_de_bloqueio": "documento bloqueado",
            "idioma_nao_suportado": "idioma não suportado", "idioma_presumido": "idioma presumido, texto curto",
            "frase_de_injecao": "frase típica de injeção de prompt", "dado_pessoal": "dado pessoal anonimizado",
            "json_invalido": "JSON inválido, nova tentativa", "json_invalido_final": "janela perdida por JSON inválido",
            "contexto_no_limite": "contexto no limite", "janelas_demais": "documento com janelas demais",
            "tempo_esgotado": "chamada sem resposta no tempo máximo", "tempo_esgotado_final": "janela perdida por tempo esgotado",
            "sustentacao_fraca": "trecho pode não sustentar o enunciado", "janela_fora_de_escopo": "janela fora de escopo",
            "trecho_nao_encontrado": "risco descartado: trecho não encontrado", "enunciado_vazio": "risco descartado: enunciado vazio",
            "ancora_inexistente": "âncora inexistente removida", "riscos_fundidos": "riscos fundidos", **MOTIVO_PT}


def contar_eventos(estado: EstadoPipeline) -> dict[str, int]:
    c: Counter = Counter()
    for e in estado.get("eventos", []):
        c[f"{e.ponto}:{e.regra}"] += e.contagem
    return dict(sorted(c.items()))


def dados_da_execucao(estado: EstadoPipeline, meta: dict) -> dict:
    """Modelo, parametros, prompt literal e respostas brutas ficam junto do resultado (Baltes et al., 2025)."""
    doc = estado["documento"]
    return dict(meta=meta, documento=doc.model_dump(exclude={"texto"}), recusado=bool(estado.get("recusado")),
                contagem=estado.get("contagem"), eventos_por_regra=contar_eventos(estado),
                riscos=[r.model_dump() for r in estado.get("riscos_finais", [])],
                eventos=[e.model_dump() for e in estado.get("eventos", [])],
                registros_llm=[r.model_dump() for r in estado.get("registros_llm", [])])


def relatorio_markdown(estado: EstadoPipeline, meta: dict) -> str:
    doc = estado["documento"]
    lin = [f"# Riscos de projeto: {doc.nome or doc.id}", "",
           f"Configuração **{meta['configuracao']}**, motor `{meta['motor']}`, LLM `{meta['modelo']}`, idioma `{meta['idioma']}`, {meta['data']}.", ""]
    if estado.get("recusado"):
        lin += ["**Documento recusado na entrada.**", ""] + [f"- {REGRA_PT.get(e.regra, e.regra)}" for e in estado["eventos"] if e.acao == "recusou"]
        return "\n".join(lin) + "\n"
    finais = estado.get("riscos_finais", [])
    sem_confianca = meta["configuracao"] == "C0"
    lin += [f"{len(finais)} riscos, {sum(r.revisao for r in finais)} marcados para revisão.", "",
            "> Confiança não é acerto, e o trecho mostra que o texto existe no documento, não que o risco está correto. "
            "Estes resultados não têm gabarito humano.", ""]
    if not finais:
        lin += ["Nenhum risco de projeto de software encontrado neste documento.", ""]
    for classe in CLASSES:
        grupo = [r for r in finais if r.classe == classe]
        if not grupo:
            continue
        lin += [f"## {CLASSE_PT[classe]} ({len(grupo)})", ""]
        for r in grupo:
            conf = "confiança não disponível" if sem_confianca else f"confiança {r.confianca:.2f}"
            marca = " **Revisar:** " + "; ".join(MOTIVO_PT.get(m, m) for m in r.motivos_revisao) + "." if r.revisao else ""
            lin.append(f"**{r.id}.** {r.enunciado} ({conf}).{marca}")
            lin += [""] + [f"> {t}" for t in r.trechos] + [""]
    c = estado.get("contagem") or {}
    lin += ["## Números dos guardrails", "", "| Medida | Quantidade |", "|---|---|"]
    lin += [f"| Riscos extraídos | {c.get('extraidos', 0)} |", f"| Descartados | {c.get('descartados', 0)} |", f"| Fundidos | {c.get('fundidos', 0)} |",
            f"| Riscos finais | {c.get('finais', 0)} |", f"| Em revisão | {c.get('em_revisao', 0)} |"]
    lin += [f"| {k.split(':')[0]}: {REGRA_PT.get(k.split(':')[1], k.split(':')[1])} | {v} |" for k, v in contar_eventos(estado).items()]
    return "\n".join(lin) + "\n"


def gravar(estado: EstadoPipeline, meta: dict, pasta: Path) -> tuple[Path, Path]:
    pasta.mkdir(parents=True, exist_ok=True)
    j, m = pasta / "resultado.json", pasta / "relatorio.md"
    j.write_text(json.dumps(dados_da_execucao(estado, meta), ensure_ascii=False, indent=1))
    m.write_text(relatorio_markdown(estado, meta))
    return j, m
