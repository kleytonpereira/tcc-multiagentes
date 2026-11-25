"""Modelos de decisao de set/2026 para o notebook de comparacao: laya-multilingual e JEV-9B.

Ambos leem a probabilidade das alternativas em UMA passada (sem gerar texto). Sao ferramentas sem artigo
revisado por pares verificado: citar o ID do Hugging Face e a data de acesso. A tecnica (classificar lendo a
probabilidade das opcoes permitidas) tem literatura: Zhao et al., ICML 2021.

- laya-multilingual (0,3B): pacote `laya`; roda na CPU (o caminho de GPU usa Triton e exige Python.h, ausente aqui).
- JEV-9B: transformers + peft; backbone em 4 bits (bitsandbytes NF4) para caber nos 6 GB. O card NAO documenta
  quantizacao: as probabilidades calibradas podem se deslocar. Declarar no texto como desvio do modelo original.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from comparacao_lib import CACHE
from comparacao_llm import corta

os.environ.setdefault("USE_TF", "0")

INSTR_CLASSE = "Qual é a origem do risco de projeto de software descrito no texto?"
INSTR_ELEM = "Qual elemento da taxonomia de riscos do SEI melhor descreve a origem do risco descrito no texto?"
DESC_CLASSE = {
    "Product Engineering": "Engenharia de Produto: risco no produto entregável (requisitos, projeto, código e teste unitário, integração e teste, especialidades de engenharia)",
    "Development Environment": "Ambiente de Desenvolvimento: risco no meio de produzir (processo e sistema de desenvolvimento, processo e métodos de gestão, ambiente de trabalho)",
    "Program Constraints": "Restrições de Programa: fatores externos ao controle direto do projeto (recursos, contrato, interfaces do programa)",
}
DESC_ELEM = {   # atributos do TBQ (Carr et al., 1993), em PT
    "Requirements": "Requisitos: estabilidade, completude, clareza e viabilidade dos requisitos",
    "Design": "Projeto: funcionalidade, prototipação, dificuldade, desempenho, testabilidade, restrições de hardware, arquitetura",
    "Code and Unit Test": "Código e teste unitário: viabilidade, teste, codificação/implementação",
    "Integration and Test": "Integração e teste: ambiente, produto, sistema",
    "Engineering Specialties": "Especialidades de engenharia: manutenibilidade, confiabilidade, segurança, fatores humanos, especificações",
    "Development Process": "Processo de desenvolvimento: formalidade, análise de requisitos, controle do produto",
    "Development System": "Sistema de desenvolvimento: capacidade, adequação, usabilidade, familiaridade, confiabilidade, suporte do sistema",
    "Management Process": "Processo de gestão: planejamento, organização do projeto, gestão de software",
    "Management Methods": "Métodos de gestão: monitoramento, gestão de pessoal, garantia da qualidade, gestão de configuração",
    "Work Environment": "Ambiente de trabalho: atitude de qualidade, cooperação",
    "Resources": "Recursos: cronograma, pessoal, orçamento, instalações",
    "Contract": "Contrato: tipo de contrato, restrições, dependências",
    "Program Interfaces": "Interfaces do programa: subcontratados, contratado principal, gerência corporativa, fornecedores, política",
}


def _probs_para(rotulos, desc):
    return [desc[r] for r in rotulos]


def laya_prediz(textos, rotulos, desc, instrucao, repo="convaiinnovations/laya-multilingual"):
    """Devolve (P n x K, predicoes). Cache em disco. Roda na CPU."""
    arq = CACHE / f"laya_{repo.split(chr(47))[-1]}_{len(rotulos)}.jsonl"
    cache = {}
    if arq.exists():
        for ln in arq.read_text().splitlines():
            d = json.loads(ln); cache[d["k"]] = d["p"]
    import laya
    ag = None
    P = []
    t0 = time.time()
    for i, t in enumerate(textos, 1):
        k = f"{instrucao[:20]}|{corta(t)}"
        if k not in cache:
            if ag is None:
                ag = laya.load(repo, device="cpu")
            q = {"q": {"type": "choice", "instructions": instrucao,
                       "criteria": {r: desc[r] for r in rotulos}}}
            r = ag.predict({"body": corta(t)}, q)["answers"]["q"]["probabilities"]
            cache[k] = [float(r.get(x, 0.0)) for x in rotulos]
            with open(arq, "a") as f:
                f.write(json.dumps({"k": k, "p": cache[k]}, ensure_ascii=False) + "\n")
        P.append(cache[k])
        if i % 100 == 0:
            print(f"   laya {i}/{len(textos)}  {time.time() - t0:.0f}s", flush=True)
    P = np.array(P)
    return P, [rotulos[j] for j in P.argmax(1)]


class Jev:
    """JEV-9B (Qwen3.5-9B + adaptador LoRA + cabeca de decisao), backbone em 4 bits, so System 1."""
    REPO = "autotrust/JEV-9B"
    LETRAS = "ABCDEFGHIJKLMNOP"

    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        raiz = snapshot_download(self.REPO)
        self.tok = AutoTokenizer.from_pretrained(raiz)
        # embeddings e lm_head ficam na CPU (so lookup / nunca usado): cabem os 32 blocos em 4 bits na GPU
        dm = {"model.embed_tokens": "cpu", "model.norm": 0, "model.rotary_emb": 0, "lm_head": "cpu"}
        dm.update({f"model.layers.{i}": 0 for i in range(32)})
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=True)
        base = AutoModelForCausalLM.from_pretrained(raiz, quantization_config=bnb, device_map=dm, dtype=torch.bfloat16)
        base.load_adapter(os.path.join(raiz, "adapter"), adapter_name="jev")   # sem merge (base quantizada)
        base.set_adapter("jev")
        self.model = base
        self.model.eval()
        bb = self.model.model
        bb.rotary_emb.to("cuda")          # buffer nao-persistente (inv_freq) pode ficar na CPU com o device_map
        for n, bf in bb.named_buffers():
            if bf.device.type == "cpu" and not n.startswith("embed_tokens"):
                bf.data = bf.data.to("cuda")
        head = load_file(os.path.join(raiz, "head.safetensors"))
        self.W, self.b = head["proj.weight"].float().to("cuda"), head["proj.bias"].float().to("cuda")
        self.cfg = json.load(open(os.path.join(raiz, "judge_config.json")))
        self.temp = json.load(open(os.path.join(raiz, "calibration.json")))["per_kind"]["choice"]
        self.inicio = self.cfg["slots"]["ranges"]["choice"][0]

    def prompt(self, estado, pergunta, opcoes):
        linhas = [f"{self.LETRAS[i]}) {o}" for i, o in enumerate(opcoes)]
        return f"[kind] choice\n[state] {estado}\n[question] {pergunta}\n[options]\n" + "\n".join(linhas) + "\n[decision]:"

    def probs(self, estado, pergunta, opcoes):
        torch = self.torch
        ids = self.tok(self.prompt(estado, pergunta, opcoes), return_tensors="pt", add_special_tokens=False)
        backbone = self.model.model
        with torch.no_grad():
            emb = backbone.embed_tokens(ids["input_ids"].cpu()).to("cuda", dtype=torch.bfloat16)
            h = backbone(inputs_embeds=emb, attention_mask=ids["attention_mask"].to("cuda")).last_hidden_state[0, -1].float()
        lg = (self.W @ h + self.b) / self.temp
        return torch.softmax(lg[self.inicio:self.inicio + len(opcoes)], 0).cpu().numpy()


def jev_prediz(jev: Jev, textos, rotulos, desc, instrucao, tag):
    arq = CACHE / f"jev_{tag}_{len(rotulos)}.jsonl"
    cache = {}
    if arq.exists():
        for ln in arq.read_text().splitlines():
            d = json.loads(ln); cache[d["k"]] = d["p"]
    opcoes = [desc[r] for r in rotulos]
    P, t0 = [], time.time()
    for i, t in enumerate(textos, 1):
        k = f"{instrucao[:20]}|{corta(t)}"
        if k not in cache:
            cache[k] = [float(x) for x in jev.probs(corta(t, 200), instrucao, opcoes)]
            with open(arq, "a") as f:
                f.write(json.dumps({"k": k, "p": cache[k]}, ensure_ascii=False) + "\n")
        P.append(cache[k])
        if i % 50 == 0:
            print(f"   JEV {i}/{len(textos)}  {time.time() - t0:.0f}s", flush=True)
    P = np.array(P)
    return P, [rotulos[j] for j in P.argmax(1)]
