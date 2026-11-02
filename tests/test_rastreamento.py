from contextlib import contextmanager

from tcc_pipeline import rastreamento as ra
from tcc_pipeline.esquema import EventoGuardrail, RiscoExtraido
from tcc_pipeline.grafo import ORDEM, Nos, construir_grafo

SEGREDO = "texto confidencial do relatorio"


class Span:
    def __init__(self, nome, log):
        self.nome, self.log = nome, log

    def update(self, metadata=None):
        self.log.append((self.nome, metadata))


class Cliente:
    def __init__(self):
        self.log, self.enviado = [], False

    @contextmanager
    def start_as_current_observation(self, name, as_type, metadata=None):
        self.log.append((name, metadata))
        yield Span(name, self.log)

    def flush(self):
        self.enviado = True


def test_sem_chaves_fica_desligado(monkeypatch, tmp_path):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(ra, "carregar_env", lambda: None)
    assert ra.criar_rastreador() is None


def test_servidor_fora_do_ar_desliga_sem_quebrar(monkeypatch, capsys):
    monkeypatch.setattr(ra, "carregar_env", lambda: None)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-teste")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-teste")
    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")
    assert ra.criar_rastreador() is None
    assert "desligado" in capsys.readouterr().err


def test_env_nao_sobrescreve_o_ambiente(monkeypatch, tmp_path):
    p = tmp_path / ".env"
    p.write_text('# comentario\nLANGFUSE_PUBLIC_KEY="do-arquivo"\nLANGFUSE_HOST=http://x\n')
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "do-ambiente")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    ra.carregar_env(p)
    import os
    assert os.environ["LANGFUSE_PUBLIC_KEY"] == "do-ambiente" and os.environ["LANGFUSE_HOST"] == "http://x"
    del os.environ["LANGFUSE_HOST"]


def test_cada_no_aparece_e_nenhum_texto_e_enviado():
    c = Cliente()
    r = RiscoExtraido(enunciado=SEGREDO, trechos=[SEGREDO], janelas=[0])

    def extrator(_):
        return {"riscos_brutos": [r], "eventos": [EventoGuardrail(ponto="G1", regra="dado_pessoal", acao="anonimizou", detalhe=SEGREDO)]}
    g = construir_grafo(Nos(extrator=extrator), ra.Rastreador(c))
    rast = ra.Rastreador(c)
    with rast.execucao({"configuracao": "C2"}):
        g.invoke({"documento": None})
    nomes = [n for n, _ in c.log]
    assert all(n in nomes for n in ORDEM) and nomes[0] == "pipeline" and c.enviado
    assert SEGREDO not in str(c.log)
    assert ("extrator", {"riscos_brutos": 1, "eventos": {"dado_pessoal": 1}}) in c.log


def test_sem_rastreador_o_grafo_nao_muda():
    assert construir_grafo(Nos(), None).invoke({"recusado": False}) == {"recusado": False}
