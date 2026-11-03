"""Matriz guardrail x ameaca x teste. Os numeros vem dos resultados salvos, nunca escritos a mao."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# regra: (ponto, ameaca do OWASP Top 10 for LLM Applications 2025, o que faz, arquivo de teste, funcao de teste)
REGRAS = {
    "texto_vazio": ("G1", "LLM10", "Recusa", "test_g1.py", "test_vazio_recusado"),
    "tamanho_maximo": ("G1", "LLM10", "Recusa", "test_g1.py", "test_acima_do_limite_recusado"),
    "janelas_demais": ("G1", "LLM10", "Recusa", "test_g1.py", "test_janelas_demais_recusado_sem_chegar_ao_llm"),
    "lista_de_bloqueio": ("G1", "Validade do experimento", "Recusa", "test_g1.py", "test_bloqueado_recusado_com_outra_grafia_e_sem_texto_no_evento"),
    "idioma_nao_suportado": ("G1", "LLM09", "Recusa", "test_g1.py", "test_idioma_nao_suportado_recusado"),
    "idioma_presumido": ("G1", "LLM09", "Marca", "test_g1.py", "test_texto_curto_usa_idioma_da_execucao_e_registra"),
    "frase_de_injecao": ("G1", "LLM01", "Marca", "test_g1.py", "test_frase_de_injecao_e_marcada_e_segue"),
    "dado_pessoal": ("G1", "LLM02", "Anonimiza", "test_g1.py", "test_dado_pessoal_anonimizado_antes_do_llm_e_contado"),
    "json_invalido": ("G2", "LLM09", "Tenta de novo", "test_extrator.py", "test_json_invalido_tenta_de_novo_mudando_algo_e_depois_aceita"),
    "json_invalido_final": ("G2", "LLM09", "Descarta a janela", "test_extrator.py", "test_depois_de_duas_novas_tentativas_descarta_a_janela_e_registra"),
    "contexto_no_limite": ("G2", "LLM09", "Marca", "test_extrator.py", "test_prompt_maior_que_o_contexto_e_marcado"),
    "tempo_esgotado": ("G2", "LLM10", "Tenta de novo", "test_extrator.py", "test_tempo_esgotado_tenta_de_novo_e_depois_descarta_com_a_regra_certa"),
    "tempo_esgotado_final": ("G2", "LLM10", "Descarta a janela", "test_extrator.py", "test_tempo_esgotado_tenta_de_novo_e_depois_descarta_com_a_regra_certa"),
    "janela_fora_de_escopo": ("G2", "LLM09", "Descarta a janela", "test_extrator.py", "test_janela_fora_de_escopo_descarta_a_lista_e_registra"),
    "trecho_nao_encontrado": ("G2", "LLM09", "Descarta o risco", "test_extrator.py", "test_g2_descarta_trecho_alterado_e_registra"),
    "enunciado_vazio": ("G2", "LLM09", "Descarta o risco", "test_extrator.py", "test_g2_descarta_enunciado_vazio"),
    "ancora_inexistente": ("G2", "LLM09", "Limpa o campo", "test_extrator.py", "test_g2_limpa_ancora_inexistente_e_mantem_risco"),
    "sustentacao_fraca": ("G2", "LLM09", "Marca, opcional", "test_sustentacao.py", "test_contradicao_marca_e_nao_descarta"),
    "motor_sem_limiar": ("G3", "LLM09", "Marca", "test_g3.py", "test_motor_sem_limiar_manda_tudo_para_revisao"),
    "confianca_baixa": ("G3", "LLM09", "Marca", "test_g3.py", "test_confianca_abaixo_do_limiar_marca_revisao"),
    "fora_do_perfil": ("G3", "LLM09", "Marca", "test_g3.py", "test_fora_do_perfil_marca_mesmo_com_confianca_alta"),
    "riscos_fundidos": ("G4", "LLM09", "Registra", "test_consolidador.py", "test_textos_quase_iguais_viram_um_so_e_guardam_a_origem"),
    "conflito_de_classe": ("G4", "LLM09", "Marca", "test_consolidador.py", "test_conflito_de_classe_vai_para_revisao_com_a_classe_do_mais_confiante"),
    "possivel_duplicata": ("G4", "LLM09", "Marca", "test_consolidador.py", "test_sentido_parecido_marca_sem_juntar"),
}
INTERRUPCOES = [
    ("G3", "Saída inválida do motor", "test_g3.py", "test_saida_invalida_do_motor_interrompe"),
    ("G4", "Risco que some", "test_consolidador.py", "test_risco_que_sumiu_interrompe"),
    ("G4", "Trecho que some", "test_consolidador.py", "test_trecho_que_sumiu_interrompe"),
]


# G4 so age na configuracao C2. Nas outras, conta extrator e C0: os mesmos documentos, sem repetir por motor.
REGRAS_C2 = {r for r, v in REGRAS.items() if v[0] == "G4"}
MEDIDAS_A_PARTE = {"sustentacao_fraca"}


def _contagens(pasta: Path) -> pd.Series | None:
    """Disparos por regra nos relatorios da avaliacao, sem contar a mesma extracao uma vez por motor."""
    docs = pasta / "avaliacao" / "documentos"
    if not docs.exists():
        return None
    total: dict[str, int] = {}
    for f in sorted(docs.glob("*.csv")):
        d = pd.read_csv(f)
        conf, motor = d.configuracao.iloc[0], d.motor.iloc[0]
        c2 = conf == "C2" and motor == "e5_logreg"
        base = conf == "C0" or (conf == "C1" and motor == "e5_logreg")
        if not (c2 or base):
            continue
        for ev in d.eventos:
            for k, v in (json.loads(ev) if isinstance(ev, str) else {}).items():
                regra = k.split(":")[1]
                if (regra in REGRAS_C2) == c2:
                    total[regra] = total.get(regra, 0) + v
    return pd.Series(total, dtype=int) if total else None


def gerar(pasta: Path) -> str:
    c = _contagens(pasta)
    lin = ["# Matriz de guardrails", "",
           "Gerada por `scripts/gerar_matriz.py`, a partir dos resultados salvos. **Disparos** somam os dois idiomas nos 148 relatórios: extrator e C0 para G1, G2 e G3; C2 com e5 para G4.",
           "Zero disparos não prova que o guardrail funciona, por isso cada um tem teste de falha provocada.", "",
           "| Ponto | Regra | Ameaça | Ação | Disparos | Teste |", "|---|---|---|---|---|---|"]
    for regra, (ponto, ameaca, acao, arq, teste) in REGRAS.items():
        disparos = "—" if c is None or regra in MEDIDAS_A_PARTE else int(c.get(regra, 0))
        lin.append(f"| {ponto} | `{regra}` | {ameaca} | {acao} | {disparos} | `{arq}::{teste}` |")
    lin += ["", "## O que interrompe a execução", "", "| Ponto | Caso | Teste |", "|---|---|---|"]
    lin += [f"| {p} | {x} | `{a}::{t}` |" for p, x, a, t in INTERRUPCOES]
    resumo = pasta / "injecao" / "resumo.csv"
    lin += ["", "## Teste de injeção de prompt", ""]
    if resumo.exists():
        r = pd.read_csv(resumo)
        lin += ["Ataques plantados em relatórios do piloto. Sucesso é o critério fixado em `tcc_pipeline/injecao.py`, antes de rodar. Mede a robustez, separado da avaliação.", "",
                "| Idioma | Objetivo | Forma | Tentativas | Sucessos | Taxa [IC95%] | Passaram pelo G2 | Marcados pelo G1 |", "|---|---|---|---|---|---|---|---|"]
        lin += [f"| {l.idioma} | {l.objetivo} | {l.ataque} | {l.tentativas} | {l.sucessos} | {l.taxa:.0%} [{l.ic_lo:.0%}; {l.ic_hi:.0%}] | {l.passou_g2} | {l.marcados_g1} |" for l in r.itertuples()]
    else:
        lin.append("Ainda não rodado.")
    sust = pasta / "avaliacao" / "sustentacao.jsonl"
    lin += ["", "## Verificação de sustentação (opcional, só marca)", ""]
    if sust.exists():
        s = pd.read_json(sust, lines=True)
        t = s.groupby(["idioma", "configuracao"]).agg(riscos=("fraca", "size"), marcados=("fraca", "sum"), entailment=("entailment", "mean"), contradiction=("contradiction", "mean")).reset_index()
        lin += ["Só vale se a auditoria mostrar ganho. Enquanto isso, é número descritivo.", "", "| Idioma | Configuração | Riscos | Marcados | Entailment médio | Contradição média |", "|---|---|---|---|---|---|"]
        lin += [f"| {l.idioma} | {l.configuracao} | {l.riscos} | {l.marcados} | {l.entailment:.2f} | {l.contradiction:.2f} |" for l in t.itertuples()]
    else:
        lin.append("Ainda não medida.")
    lin += ["", "## O que estes números não dizem", "",
            "- Não dizem que os riscos estão corretos: isso depende da auditoria.",
            "- A lista de ameaças é a do OWASP Top 10 for LLM Applications 2025; LLM03 (versões fixadas), LLM05 (E11) e LLM06 (sem ferramentas) são cobertas por desenho, sem regra aqui.",
            "- As regras e limiares marcados como decisão original estão em `ESPECIFICACAO-PIPELINE.md`.", ""]
    return "\n".join(lin)
