"""Aplicacao web local: enviar, acompanhar, ver, revisar, comparar e auditar.

As paginas sao geradas no servidor. O Jinja2 escapa todo texto, porque o que sai do documento e do LLM nao e confiavel.
"""
from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..analista.base import CLASSES
from ..analista.registro import MOTORES
from ..avaliacao import COLUNAS_AUDITORIA, COLUNAS_JANELAS, CRITERIOS, LETRA_CLASSE
from ..corpus import EXPERIMENTOS, normalizar
from ..entrada import LEITORES
from ..execucao import EXECUCOES
from ..grafo import ORDEM
from ..saida import CLASSE_PT, MOTIVO_PT, REGRA_PT
from .banco import Banco
from .fila import Trabalhador, gpu_ocupada

AQUI = Path(__file__).parent
TAMANHO_MAXIMO = 50 * 1024 * 1024
AUDITORIA_PADRAO = EXPERIMENTOS / "pipeline" / "avaliacao" / "auditoria"
HOSTS_LOCAIS = {"127.0.0.1", "localhost"}
ACOES = {"confirmar": "Confirmado", "corrigir": "Classe corrigida", "rejeitar": "Rejeitado"}
ESTADOS = {"na_fila": "Na fila", "rodando": "Rodando", "concluida": "Concluída", "recusado": "Recusado na entrada", "erro": "Erro"}
NOME_NO = {"g1": "G1, entrada", "extrator": "Extrator", "g2": "G2, trechos", "analista": "Analista", "g3": "G3, revisão", "consolidador": "Consolidador", "g4": "G4, conta"}
NOME_MOTOR = {"e5_logreg": "e5 + LogReg", "serafim335_logreg": "Serafim-335m + LogReg", "tfidf_svm": "TF-IDF + SVM", "qwen3_dinamico": "Qwen3-8B dinâmico", "c0": "C0, prompt único"}
PLANILHAS = {
    "enunciados": dict(titulo="Enunciados", arquivo="planilha_auditoria.csv", saida="auditoria_preenchida.csv", colunas=COLUNAS_AUDITORIA, obrigatorios=CRITERIOS),
    "janelas": dict(titulo="Janelas descartadas", arquivo="planilha_janelas.csv", saida="janelas_preenchida.csv", colunas=COLUNAS_JANELAS, obrigatorios=["trata_de_desenvolvimento_de_software"]),
}


def _resultado(e: dict) -> dict | None:
    if not e or not e["pasta"]:
        return None
    arq = Path(e["pasta"]) / "resultado.json"
    return json.loads(arq.read_text()) if arq.exists() else None


def _eh_local(host: str | None) -> bool:
    return (host or "").split(":")[0].strip("[]") in HOSTS_LOCAIS


def criar_app(banco: Banco | None = None, executar=None, ocupada=gpu_ocupada, auditoria: Path = AUDITORIA_PADRAO, uploads: Path | None = None,
              hosts_extras: set[str] = frozenset(), iniciar_fila: bool = True) -> FastAPI:
    banco = banco or Banco(EXECUCOES / "app.db")
    uploads = uploads or EXECUCOES / "uploads"
    if executar is None:
        from ..execucao import executar as executar_real
        executar = executar_real
    trabalhador = Trabalhador(banco, executar, ocupada)

    @asynccontextmanager
    async def ciclo(_):
        if iniciar_fila:
            trabalhador.iniciar()
        yield
        trabalhador.parar()

    app = FastAPI(title="Pipeline de riscos", lifespan=ciclo)
    app.state.banco, app.state.trabalhador = banco, trabalhador
    app.mount("/static", StaticFiles(directory=AQUI / "static"), name="static")
    paginas = Jinja2Templates(directory=AQUI / "templates")
    paginas.env.filters["data"] = lambda v: datetime.fromisoformat(v).strftime("%d/%m/%Y %H:%M") if v else ""
    paginas.env.globals.update(CLASSES=CLASSES, CLASSE_PT=CLASSE_PT, MOTIVO_PT=MOTIVO_PT, REGRA_PT=REGRA_PT, ACOES=ACOES, ESTADOS=ESTADOS, NOME_MOTOR=NOME_MOTOR)

    @app.middleware("http")
    async def so_local(request: Request, proximo):
        """Sem login, entao outro site nao pode mandar comandos para esta aplicacao pelo navegador."""
        host, origem = request.headers.get("host"), request.headers.get("origin")
        if not (_eh_local(host) or (host or "").split(":")[0] in hosts_extras):
            return PlainTextResponse("Só acesso local.", status_code=403)
        if request.method == "POST" and origem and origem.split("//")[-1] != host:
            return PlainTextResponse("Origem não permitida.", status_code=403)
        return await proximo(request)

    # ------------------------------------------------------- nova execucao
    def _pagina_nova(request, erro="", status=200):
        return paginas.TemplateResponse(request, "nova.html", dict(erro=erro, motores=MOTORES, gpu=ocupada(), extensoes=sorted(LEITORES)), status_code=status)

    @app.get("/")
    def nova(request: Request):
        return _pagina_nova(request)

    @app.post("/executar")
    async def criar_execucao(request: Request, tipo: str = Form(""), configuracao: str = Form("C2"), motor: str = Form("e5_logreg"), idioma: str = Form("pt"),
                             texto: str = Form(""), lote: str = Form(""), arquivo: UploadFile | None = None):
        if configuracao not in ("C0", "C1", "C2") or idioma not in MOTORES:
            return _pagina_nova(request, "Configuração ou idioma inválido.", 400)
        if configuracao != "C0" and motor not in MOTORES[idioma]:
            return _pagina_nova(request, f"O motor {NOME_MOTOR.get(motor, motor)} não existe para o idioma escolhido.", 400)
        uploads.mkdir(parents=True, exist_ok=True)
        if not tipo:   # a tela nao pede para escolher: vale o campo que foi preenchido
            preenchidos = [k for k, v in (("arquivo", arquivo is not None and arquivo.filename), ("texto", texto.strip()), ("lote", lote.strip())) if v]
            if len(preenchidos) != 1:
                return _pagina_nova(request, "Preencha um dos três campos: arquivo, texto ou número do relatório." if not preenchidos else "Preencha só um dos campos: arquivo, texto ou número do relatório.", 400)
            tipo = preenchidos[0]
        if tipo == "texto":
            if not texto.strip():
                return _pagina_nova(request, "Cole um texto antes de enviar.", 400)
            caminho = uploads / f"{uuid.uuid4().hex}.txt"
            caminho.write_text(texto, encoding="utf-8")
            valor, nome = str(caminho), "Texto colado"
        elif tipo == "arquivo":
            if arquivo is None or not arquivo.filename:
                return _pagina_nova(request, "Escolha um arquivo.", 400)
            sufixo = Path(arquivo.filename).suffix.lower()
            if sufixo not in LEITORES:
                return _pagina_nova(request, f"Formato {sufixo or 'sem extensão'} não suportado. Use {', '.join(sorted(LEITORES))}.", 400)
            dados = await arquivo.read(TAMANHO_MAXIMO + 1)
            if len(dados) > TAMANHO_MAXIMO:
                return _pagina_nova(request, "Arquivo acima de 50 MB.", 400)
            # o nome enviado nunca vira caminho no disco: so aparece na tela
            caminho = uploads / f"{uuid.uuid4().hex}{sufixo}"
            caminho.write_bytes(dados)
            valor, nome = str(caminho), Path(arquivo.filename).name
        elif tipo == "lote":
            if not lote.strip().isdigit():
                return _pagina_nova(request, "Informe o número do relatório do LLIS.", 400)
            valor, nome = lote.strip(), f"LLIS {lote.strip()}"
        else:
            return _pagina_nova(request, "Tipo de entrada inválido.", 400)
        i = banco.criar(tipo, valor, nome, configuracao, None if configuracao == "C0" else motor, idioma)
        return RedirectResponse(f"/execucoes/{i}", status_code=303)

    # ------------------------------------------------------- progresso e resultado
    def _execucao_ou_404(i: int) -> dict:
        e = banco.execucao(i)
        if e is None:
            raise HTTPException(404, "Execução não encontrada")
        return e

    @app.get("/execucoes/{i}")
    def ver(request: Request, i: int, so_revisao: bool = False):
        e = _execucao_ou_404(i)
        if e["estado"] in ("na_fila", "rodando"):
            feitos = ORDEM[:ORDEM.index(e["no_atual"]) + 1] if e["no_atual"] in ORDEM else []
            return paginas.TemplateResponse(request, "progresso.html", dict(e=e, nos=NOME_NO, feitos=feitos, posicao=banco.posicao_na_fila(i)))
        r = _resultado(e)
        riscos = (r or {}).get("riscos", [])
        return paginas.TemplateResponse(request, "resultado.html", dict(e=e, r=r, so_revisao=so_revisao, riscos=[x for x in riscos if x["revisao"] or not so_revisao],
                                                                       total=len(riscos), revisoes=banco.revisoes(i)))

    @app.post("/execucoes/{i}/riscos/{risco}/revisao")
    def revisar(i: int, risco: str, acao: str = Form(...), classe: str = Form(""), comentario: str = Form("")):
        e = _execucao_ou_404(i)
        ids = {x["id"] for x in (_resultado(e) or {}).get("riscos", [])}
        if risco not in ids:
            raise HTTPException(404, "Risco não encontrado")
        if acao not in ACOES or (acao == "corrigir" and classe not in CLASSES):
            raise HTTPException(400, "Revisão inválida: para corrigir, escolha a classe.")
        banco.revisar(i, risco, acao, classe if acao == "corrigir" else None, comentario.strip())
        return RedirectResponse(f"/execucoes/{i}#{risco}", status_code=303)

    @app.get("/execucoes/{i}/baixar/{qual}")
    def baixar(i: int, qual: str):
        e = _execucao_ou_404(i)
        nomes = dict(json="resultado.json", md="relatorio.md")
        if qual not in nomes or not e["pasta"]:
            raise HTTPException(404, "Arquivo não encontrado")
        return FileResponse(Path(e["pasta"]) / nomes[qual], filename=f"execucao-{i}-{nomes[qual]}")

    @app.get("/historico")
    def historico(request: Request):
        return paginas.TemplateResponse(request, "historico.html", dict(execucoes=banco.execucoes()))

    # ------------------------------------------------------- comparacao
    @app.get("/comparar")
    def comparar(request: Request, a: int | None = None, b: int | None = None):
        prontas = [e for e in banco.execucoes() if e["estado"] == "concluida"]
        ctx = dict(prontas=prontas, a=a, b=b, comp=None)
        if a and b:
            ea, eb = _execucao_ou_404(a), _execucao_ou_404(b)
            ra, rb = _resultado(ea), _resultado(eb)
            if not (ra and rb):
                raise HTTPException(400, "As duas execuções precisam estar concluídas.")
            ctx["comp"] = _comparar(ea, ra, eb, rb)
        return paginas.TemplateResponse(request, "comparar.html", ctx)

    # ------------------------------------------------------- auditoria
    def _planilha(nome: str) -> tuple[dict, pd.DataFrame | None]:
        if nome not in PLANILHAS:
            raise HTTPException(404, "Planilha não encontrada")
        cfg = PLANILHAS[nome]
        arq = auditoria / cfg["arquivo"]
        return cfg, pd.read_csv(arq, keep_default_na=False) if arq.exists() else None

    @app.get("/auditoria")
    def auditorias(request: Request):
        linhas = []
        for nome, cfg in PLANILHAS.items():
            _, d = _planilha(nome)
            linhas.append(dict(nome=nome, titulo=cfg["titulo"], total=None if d is None else len(d), respondidas=len(banco.respostas(nome)), concluida=(auditoria / cfg["saida"]).exists()))
        return paginas.TemplateResponse(request, "auditoria.html", dict(linhas=linhas))

    # vem antes das rotas com {n}: senao "concluir" seria lido como o numero de um item
    @app.post("/auditoria/{nome}/concluir")
    def concluir(nome: str):
        """Grava o CSV que os scripts de analise leem. Depois disto, as respostas nao mudam."""
        cfg, d = _planilha(nome)
        if d is None:
            raise HTTPException(404, "Planilha não encontrada")
        resp = banco.respostas(nome)
        faltam = sorted(set(d.n) - set(resp))
        if faltam:
            raise HTTPException(400, f"Faltam {len(faltam)} itens.")
        saida = auditoria / cfg["saida"]
        if not saida.exists():
            preenchida = d.copy()
            for c in cfg["colunas"]:
                if c not in ("n", "enunciado", "trecho", "texto"):
                    preenchida[c] = [resp[int(n)].get(c, "") for n in preenchida.n]
            preenchida[cfg["colunas"]].to_csv(saida, index=False)
        return RedirectResponse("/auditoria", status_code=303)

    @app.get("/auditoria/{nome}/{n}")
    def auditar(request: Request, nome: str, n: int):
        cfg, d = _planilha(nome)
        if d is None or n not in set(d.n):
            raise HTTPException(404, "Item não encontrado")
        # so le a planilha cega: a chave com a origem de cada linha nunca e aberta aqui
        linha = d[d.n == n].iloc[0].to_dict()
        return paginas.TemplateResponse(request, f"auditar_{nome}.html", dict(nome=nome, cfg=cfg, linha=linha, resp=banco.respostas(nome).get(n, {}), total=len(d), n=n,
                                                                             respondidas=len(banco.respostas(nome)), classes=LETRA_CLASSE, concluida=(auditoria / cfg["saida"]).exists()))

    @app.post("/auditoria/{nome}/{n}")
    async def responder(request: Request, nome: str, n: int):
        cfg, d = _planilha(nome)
        if d is None or n not in set(d.n):
            raise HTTPException(404, "Item não encontrado")
        if (auditoria / cfg["saida"]).exists():
            raise HTTPException(409, "Esta auditoria já foi concluída: as respostas não mudam mais.")
        form = await request.form()
        dados = {c: str(form.get(c, "")).strip() for c in cfg["colunas"] if c not in ("n", "enunciado", "trecho", "texto")}
        for c in cfg["obrigatorios"]:
            if dados.get(c) not in ("S", "N"):
                raise HTTPException(400, "Responda S ou N em todos os critérios.")
        if nome == "enunciados" and dados.get("classe_humana") not in ("", "A", "B", "C"):
            raise HTTPException(400, "Classe inválida.")
        banco.responder(nome, n, dados)
        proximo = sorted(x for x in d.n if x > n)
        return RedirectResponse(f"/auditoria/{nome}/{proximo[0]}" if proximo else "/auditoria", status_code=303)

    return app


def _comparar(ea: dict, ra: dict, eb: dict, rb: dict) -> dict:
    """Lado a lado, cruzando pelo enunciado: e o que identifica o mesmo risco em duas execucoes."""
    por_a = {normalizar(x["enunciado"]): x for x in ra["riscos"]}
    por_b = {normalizar(x["enunciado"]): x for x in rb["riscos"]}
    comuns = [dict(enunciado=por_a[k]["enunciado"], a=por_a[k], b=por_b[k], iguais=por_a[k]["classe"] == por_b[k]["classe"]) for k in por_a if k in por_b]
    return dict(a=ea, b=eb, ca=ra.get("contagem") or {}, cb=rb.get("contagem") or {}, mesmo_documento=ra["documento"]["hash"] == rb["documento"]["hash"], comuns=comuns,
                iguais=sum(c["iguais"] for c in comuns), so_a=[por_a[k] for k in por_a if k not in por_b], so_b=[por_b[k] for k in por_b if k not in por_a])


def main() -> None:
    import uvicorn
    # so escuta na propria maquina: nao ha login
    uvicorn.run(criar_app(), host="127.0.0.1", port=int(os.environ.get("PORT", 8765)))


if __name__ == "__main__":
    main()
