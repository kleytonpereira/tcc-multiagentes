"""Prompt único de FILTRO + ROTULAGEM (taxonomia SEI, 3 classes).

Fonte única do conteúdo do prompt. Os 4 textos usados nos experimentos são
renderizações deste arquivo: 2 formatos (F1 markdown, F2 tags) x 2 ordens das
classes (O1 = ordem do SEI, O2 = invertida). O conteúdo é idêntico entre as
variantes; muda só a forma (Sclar et al., 2024) e a ordem (Zheng et al., 2024).

Decisões, com precedente em METODOLOGIA.md Parte 4:
- sem chain-of-thought; saída JSON com a chave de decisão primeiro (Tam et al., 2024)
- codebook = definições do SEI (Carr et al., 1993)
  (tradução de Carr et al., 1993, Apêndice A); 13 elementos só como texto de apoio
- nomes canônicos em inglês como verbalizador (Li, Zhao & Scarton)
- 2 exemplos por classe, do Garcia, balanceados e intercalados (Zhao et al., 2021)

Uso:  python prompt_builder.py   -> grava os 4 textos renderizados em prompts/<VERSAO>/
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# Versão ativa. As anteriores continuam reproduzíveis: TCC_PROMPT_VERSAO=v1 python ...
VERSOES = ("v1", "v2")
VERSAO = os.environ.get("TCC_PROMPT_VERSAO", "v2")
assert VERSAO in VERSOES, VERSAO

PE, DE, PC = "Product Engineering", "Development Environment", "Program Constraints"
ORDENS = {"O1": [PE, DE, PC], "O2": [PC, DE, PE]}
FORMATOS = ("F1", "F2")

MOTIVOS = ["fora_escopo", "so_recomendacao", "so_efeito", "sem_origem"]

# --------------------------------------------------------------------------
# Codebook (definições do SEI, Carr et al., 1993, condensadas)
# --------------------------------------------------------------------------
CLASSES = {
    PE: {
        "definicao": (
            "Atividades de engenharia de sistemas e de software envolvidas na criação de um "
            "sistema que satisfaça os requisitos especificados e as expectativas do cliente: "
            "análise e especificação de requisitos, projeto e implementação de software, "
            "integração de hardware e software, e teste de software e de sistema. Compreende "
            "os fatores técnicos associados ao produto entregável em si, independentemente "
            "dos processos ou ferramentas usados para produzi-lo e das restrições impostas "
            "por recursos finitos ou fatores externos fora do controle do programa."
        ),
        "origem": (
            "requisitos tecnicamente difíceis ou impossíveis de implementar; análise "
            "inadequada de requisitos ou de especificação de projeto; especificações de "
            "projeto ou de codificação de baixa qualidade."
        ),
        "nao_usar": (
            "se o problema está na ferramenta, no processo ou na equipe, é Development "
            "Environment; se vem de fora do projeto (contrato, cliente, orçamento "
            "corporativo), é Program Constraints."
        ),
        "elementos": {
            "Requirements": (
                "qualidade da especificação de requisitos e dificuldade de implementar um "
                "sistema que os satisfaça (estabilidade, completude, clareza, validade, "
                "viabilidade, precedência, escala)."
            ),
            "Design": (
                "projeto e viabilidade de algoritmos, funções e requisitos de desempenho; "
                "interfaces internas e externas do produto; testabilidade; restrições de "
                "hardware; software não desenvolvido pela equipe."
            ),
            "Code and Unit Test": (
                "qualidade e estabilidade das especificações de software ou de interface, "
                "e restrições que dificultam a implementação ou o teste unitário."
            ),
            "Integration and Test": (
                "planejamento, execução e instalações de integração e teste, do produto e "
                "da integração do produto no ambiente do sistema ou do site."
            ),
            "Engineering Specialties": (
                "requisitos de especialidades (manutenibilidade, confiabilidade, safety, "
                "security, fatores humanos, especificações), em geral tratados por "
                "especialistas que não estão em tempo integral no projeto."
            ),
        },
    },
    DE: {
        "definicao": (
            "O ambiente do projeto e o processo usado para engenheirar um produto de "
            "software: o processo de desenvolvimento, o sistema de desenvolvimento, os "
            "métodos de gerência e o ambiente de trabalho."
        ),
        "origem": (
            "processo mal planejado, definido, documentado ou comunicado; ferramentas e "
            "equipamentos de desenvolvimento inadequados ou pouco conhecidos; gerência "
            "inexperiente ou mal organizada; problemas de comunicação, cooperação e moral "
            "dentro da equipe."
        ),
        "nao_usar": (
            "se o risco está no produto entregável, é Product Engineering; se é imposto de "
            "fora do projeto, é Program Constraints."
        ),
        "elementos": {
            "Development Process": (
                "processo pelo qual a equipe se propõe a satisfazer os requisitos; processo "
                "mal planejado, definido ou documentado, inadequado às atividades, mal "
                "comunicado à equipe ou sem uso reforçado."
            ),
            "Development System": (
                "ferramentas de hardware e software e equipamentos de apoio usados no "
                "desenvolvimento (compiladores, simuladores, equipamento de teste, sistemas "
                "hospedeiros): capacidade, adequação, usabilidade, familiaridade, "
                "confiabilidade, suporte."
            ),
            "Management Process": (
                "planejar, monitorar e controlar orçamento e prazo; controlar a definição, "
                "implementação e teste do produto; gerenciar o pessoal do projeto; "
                "organização do projeto e experiência dos gerentes; interação dos gerentes "
                "com a equipe e com pessoal externo."
            ),
            "Management Methods": (
                "métodos para gerenciar o desenvolvimento e o pessoal: monitoramento de "
                "progresso, seleção e treinamento da equipe, garantia de qualidade, "
                "gerência de configuração."
            ),
            "Work Environment": (
                "atitudes e relações humanas no ambiente do projeto: atitude em relação à "
                "qualidade, cooperação, comunicação, moral."
            ),
        },
    },
    PC: {
        "definicao": (
            "Os fatores \"externos\" do projeto: fatores que podem estar fora do controle do "
            "projeto, mas que ainda assim podem ter efeitos maiores sobre seu sucesso ou "
            "constituir fontes de risco substancial."
        ),
        "origem": (
            "recursos que o projeto não controla (pessoal, orçamento, prazo imposto, "
            "instalações); termos e dependências contratuais; cliente, fornecedores, "
            "subcontratadas, gerência corporativa e política organizacional."
        ),
        "nao_usar": (
            "teste decisivo: o projeto poderia ter evitado isso por decisão própria? Se "
            "sim, não é Program Constraints."
        ),
        "elementos": {
            "Resources": (
                "recursos que o programa depende de fatores fora de seu controle para obter "
                "e manter: prazo, pessoal, orçamento, instalações. Prazo aqui é para riscos "
                "cuja origem é a imposição externa do cronograma, não para riscos que "
                "resultam em atraso."
            ),
            "Contract": (
                "riscos associados ao contrato: tipo de contrato, restrições contratuais "
                "(métodos ou equipamentos exigidos), dependências contratuais de "
                "fornecedores ou de itens fornecidos pelo cliente."
            ),
            "Program Interfaces": (
                "interfaces com entidades e organizações externas ao programa: cliente, "
                "contratadas associadas, subcontratadas, contratada principal, gerência "
                "corporativa, fornecedores, política."
            ),
        },
    },
}

TAREFA = (
    "Você vai receber um enunciado tirado de um registro de riscos de projetos de "
    "software ou da literatura sobre esses riscos. Numa única resposta, faça duas coisas: "
    "(1) decida se o enunciado entra no corpus, pelos critérios C1, C2 e C3; "
    "(2) classifique o enunciado na taxonomia de riscos do SEI (Carr et al., 1993), "
    "indicando a classe e o elemento."
)

CRITERIOS = [
    ("C1", "Evento com origem",
     "O enunciado descreve um evento ou condição incerta com causa ou origem "
     "identificável. Exclua se ele descreve apenas um efeito ou consequência, como "
     "\"atraso no cronograma\" ou \"estouro de custo\" (motivo so_efeito); apenas uma "
     "recomendação ou prática prescritiva, como \"garanta que...\" (motivo "
     "so_recomendacao); ou um tópico genérico em que não se identifica a condição de "
     "risco nem sua origem (motivo sem_origem)."),
    ("C2", "Escopo",
     "O enunciado é um risco do desenvolvimento de software, isto é, do projeto que "
     "constrói um sistema com software. Exclua riscos de operação do sistema já em uso, "
     "de segurança industrial, de hardware sem relação com o software ou de negócio sem "
     "relação com o projeto (motivo fora_escopo)."),
    ("C3", "Risco único",
     "Se o enunciado reúne mais de um risco, com origens distintas, marque "
     "multiplos_riscos = true. Isso não exclui o enunciado; classifique-o pela origem "
     "predominante."),
]

NOTA_MOTIVO = (
    "Se mais de um motivo de exclusão se aplicar, use o primeiro desta ordem: "
    "fora_escopo, so_recomendacao, so_efeito, sem_origem. Quando incluir = true, "
    "motivo_exclusao = null. Mesmo quando incluir = false, preencha classe e elemento "
    "com a melhor correspondência."
)

REGRAS = [
    "Pergunte pela ORIGEM do risco, nunca pela consequência: \"de onde vem este risco?\", "
    "não \"o que ele vai atrasar ou encarecer?\". Um risco que atrasa o cronograma não é, "
    "por isso, risco de prazo.",
    "Quando há vários fatores, classifique pela origem predominante, aquela sem a qual o "
    "risco não existiria. Se duas origens forem igualmente necessárias, prefira a classe "
    "mais interna ao projeto: Product Engineering, depois Development Environment, depois "
    "Program Constraints.",
    "Product Engineering ou Development Environment? O risco está no produto entregável "
    "(Product Engineering) ou no meio usado para produzi-lo (Development Environment)? "
    "Requisito ambíguo é Product Engineering; ferramenta inadequada é Development "
    "Environment.",
    "Development Environment ou Program Constraints? O fator está sob controle do projeto "
    "(Development Environment) ou é externo a ele (Program Constraints)? Processo mal "
    "definido é Development Environment; orçamento cortado pela diretoria é Program "
    "Constraints.",
]

SAIDA = (
    "Responda somente com um objeto JSON, sem texto antes ou depois, com os campos nesta "
    "ordem: incluir (true ou false), motivo_exclusao (fora_escopo, so_recomendacao, "
    "so_efeito, sem_origem ou null), multiplos_riscos (true ou false), classe (uma das 3 "
    "classes), elemento (um dos 13 elementos)."
)

SAIDA_CHAT = (
    "Você vai receber vários enunciados, cada um com um identificador. Classifique cada "
    "enunciado de forma independente dos demais. Responda somente com um bloco de código "
    "contendo uma linha JSON por enunciado, na ordem em que aparecem, com os campos nesta "
    "ordem: id, incluir (true ou false), motivo_exclusao (fora_escopo, so_recomendacao, "
    "so_efeito, sem_origem ou null), multiplos_riscos (true ou false), classe (uma das 3 "
    "classes), elemento (um dos 13 elementos). Não escreva nada fora do bloco."
)

# --------------------------------------------------------------------------
# Exemplos: 2 por classe, do Garcia (índice = linha 0-based de sei_garcia_230.csv).
# Escolhidos por serem enunciados completos e sem quase-duplicata no Garcia,
# para não vazar rótulo para os itens avaliados. Saem da avaliação.
# --------------------------------------------------------------------------
_GARCIA = Path(__file__).resolve().parent.parent / "datasets-sei" / "sei_garcia_230.csv"


def _texto_garcia(indice: int) -> str:
    """O texto vem do arquivo de dados, que não é redistribuído com o código (sem licença declarada)."""
    if not _GARCIA.exists():
        return f"<item {indice} de sei_garcia_230.csv>"
    import csv
    with open(_GARCIA, encoding="utf-8") as f:
        return list(csv.DictReader(f))[indice]["Risks"]


EXEMPLOS = {
    PE: [(220, _texto_garcia(220), "Requirements"), (223, _texto_garcia(223), "Code and Unit Test")],
    DE: [(198, _texto_garcia(198), "Development System"), (203, _texto_garcia(203), "Work Environment")],
    PC: [(208, _texto_garcia(208), "Program Interfaces"), (217, _texto_garcia(217), "Resources")],
}
IDS_EXEMPLOS = sorted(i for exs in EXEMPLOS.values() for i, _, _ in exs)


# --------------------------------------------------------------------------
# v2 (16/10/2026) — ajuste após o erro sistemático PC -> DE da v1 na partição DEV.
# As duas mudanças vêm do texto do SEI de Carr et al. (1993)
# (tabela de atributos de C.1 Recursos), que a v1 tinha condensado demais:
#   1. Resources passa a citar os atributos Staff e Schedule com a definição do SEI
#      (adequação do quadro em número e habilidade; viabilidade das estimativas e do
#      planejamento). Sai a frase "Prazo aqui é para riscos cuja origem é a imposição
#      externa", que é um aviso da especificação, não texto do SEI.
#   2. Nova regra: origem numa entidade externa (cliente, product owner do cliente,
#      fornecedor, alta gerência) é Program Constraints mesmo quando o efeito recai sobre
#      requisitos ou processo — aplicação direta da regra 1 (origem, não consequência).
# --------------------------------------------------------------------------
if VERSAO >= "v2":
    CLASSES[PC]["origem"] = (
        "recursos de que o projeto depende e que não controla por inteiro: quadro de "
        "pessoal (número, habilidades, experiência, disponibilidade), prazo e viabilidade "
        "das estimativas, orçamento, instalações; termos e dependências contratuais; "
        "cliente, fornecedores, subcontratadas, gerência corporativa e política "
        "organizacional."
    )
    CLASSES[PC]["elementos"]["Resources"] = (
        "recursos que o programa depende de fatores fora de seu controle para obter e "
        "manter. Prazo: estabilidade do cronograma e viabilidade das estimativas e do "
        "planejamento de todas as fases. Pessoal: estabilidade e adequação do quadro em "
        "número e nível de habilidade, experiência na área técnica e no domínio, e "
        "disponibilidade quando necessário. Orçamento: estabilidade e viabilidade das "
        "estimativas. Instalações: adequação para desenvolvimento, integração e teste."
    )
    REGRAS.insert(1,
        "Se a origem é uma entidade externa ao projeto (cliente, product owner do cliente, "
        "fornecedor, subcontratada, alta gerência), a classe é Program Constraints, mesmo "
        "que o efeito recaia sobre requisitos ou processo.")


def exemplos_intercalados(ordem: list[str]):
    """A B C A B C, na ordem das classes da variante."""
    return [EXEMPLOS[c][k] + (c,) for k in range(2) for c in ordem]


def saida_json(classe: str, elemento: str, id_: str | None = None) -> str:
    return json.dumps(
        ({"id": id_} if id_ else {}) | {"incluir": True, "motivo_exclusao": None, "multiplos_riscos": False,
         "classe": classe, "elemento": elemento},
        ensure_ascii=False,
    )


def elementos_na_ordem(ordem: list[str]) -> list[str]:
    return [e for c in ordem for e in CLASSES[c]["elementos"]]


def schema_json(ordem: list[str]) -> dict:
    """Schema da saída. Ordem das propriedades = ordem pedida (decisão primeiro)."""
    return {
        "type": "object",
        "properties": {
            "incluir": {"type": "boolean"},
            "motivo_exclusao": {"type": ["string", "null"], "enum": MOTIVOS + [None]},
            "multiplos_riscos": {"type": "boolean"},
            "classe": {"type": "string", "enum": list(ordem)},
            "elemento": {"type": "string", "enum": elementos_na_ordem(ordem)},
        },
        "required": ["incluir", "motivo_exclusao", "multiplos_riscos", "classe", "elemento"],
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------
# Renderização
# --------------------------------------------------------------------------
def _f1(ordem, lote=None):
    L = ["# Tarefa", "", TAREFA, "", "## Critérios de inclusão", ""]
    for cod, nome, txt in CRITERIOS:
        L.append(f"- **{cod} — {nome}.** {txt}")
    L += ["", NOTA_MOTIVO, "", "## Classes da taxonomia do SEI", ""]
    for c in ordem:
        d = CLASSES[c]
        L += [f"### {c}", "", f"**Definição.** {d['definicao']}", "",
              f"**Origem típica.** {d['origem']}", "",
              f"**Quando não usar.** {d['nao_usar']}", "", "**Elementos:**", ""]
        L += [f"- *{e}*: {t}" for e, t in d["elementos"].items()]
        L.append("")
    L += ["## Regras de decisão", ""]
    L += [f"{i}. {r}" for i, r in enumerate(REGRAS, 1)]
    L += ["", "## Formato da resposta", "", SAIDA if lote is None else SAIDA_CHAT, "", "## Exemplos", ""]
    for k, (_, txt, el, c) in enumerate(exemplos_intercalados(ordem), 1):
        if lote is None:
            L += [f'Enunciado: "{txt}"', f"Saída: {saida_json(c, el)}", ""]
        else:
            L += [f'Enunciado E{k}: "{txt}"', f"Saída: {saida_json(c, el, f'E{k}')}", ""]
    if lote is not None:
        L += ["## Enunciados para classificar", ""]
        L += [f'{i}: "{" ".join(t.split())}"' for i, t in lote]
    return "\n".join(L).rstrip() + "\n"


def _f2(ordem, lote=None):
    L = ["<tarefa>", TAREFA, "</tarefa>", "", "<criterios>"]
    for cod, nome, txt in CRITERIOS:
        L.append(f"{cod} :: {nome.upper()} :: {txt}")
    L += [NOTA_MOTIVO, "</criterios>", "", "<taxonomia>"]
    for c in ordem:
        d = CLASSES[c]
        L += [f'<classe nome="{c}">', f"DEFINIÇÃO: {d['definicao']}",
              f"ORIGEM TÍPICA: {d['origem']}", f"QUANDO NÃO USAR: {d['nao_usar']}",
              "ELEMENTOS:"]
        L += [f"  * {e} -- {t}" for e, t in d["elementos"].items()]
        L.append("</classe>")
    L += ["</taxonomia>", "", "<regras>"]
    L += [f"({i}) {r}" for i, r in enumerate(REGRAS, 1)]
    L += ["</regras>", "", "<formato>", SAIDA if lote is None else SAIDA_CHAT, "</formato>", "", "<exemplos>"]
    for k, (_, txt, el, c) in enumerate(exemplos_intercalados(ordem), 1):
        if lote is None:
            L += ["<exemplo>", f"<enunciado>{txt}</enunciado>",
                  f"<saida>{saida_json(c, el)}</saida>", "</exemplo>"]
        else:
            L += ["<exemplo>", f'<enunciado id="E{k}">{txt}</enunciado>',
                  f"<saida>{saida_json(c, el, f'E{k}')}</saida>", "</exemplo>"]
    L.append("</exemplos>")
    if lote is not None:
        L += ["", "<enunciados>"]
        L += [f'<enunciado id="{i}">{" ".join(t.split())}</enunciado>' for i, t in lote]
        L.append("</enunciados>")
    return "\n".join(L) + "\n"


def system_prompt(formato: str, ordem_id: str) -> str:
    ordem = ORDENS[ordem_id]
    return _f1(ordem) if formato == "F1" else _f2(ordem)


def mensagem_chat(formato: str, ordem_id: str, lote: list[tuple[str, str]]) -> str:
    """Mensagem única para colar num chat: instruções + exemplos + lote de (id, texto)."""
    ordem = ORDENS[ordem_id]
    return _f1(ordem, lote) if formato == "F1" else _f2(ordem, lote)


def user_message(formato: str, texto: str) -> str:
    texto = " ".join(texto.split())
    return f'Enunciado: "{texto}"' if formato == "F1" else f"<enunciado>{texto}</enunciado>"


if __name__ == "__main__":
    out = Path(__file__).parent / VERSAO
    out.mkdir(exist_ok=True)
    for f in FORMATOS:
        for o in ORDENS:
            p = out / f"prompt_{VERSAO}_{f}_{o}.txt"
            p.write_text(system_prompt(f, o), encoding="utf-8")
            (out / f"schema_{VERSAO}_{o}.json").write_text(
                json.dumps(schema_json(ORDENS[o]), ensure_ascii=False, indent=2), encoding="utf-8")
            print(p, len(system_prompt(f, o)), "caracteres")
