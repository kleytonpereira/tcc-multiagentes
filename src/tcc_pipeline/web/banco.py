"""Banco SQLite da aplicacao. A revisao so acrescenta linhas: uma decisao nunca apaga a anterior."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ESQUEMA = """
CREATE TABLE IF NOT EXISTS execucoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, criada TEXT NOT NULL, estado TEXT NOT NULL, no_atual TEXT DEFAULT '',
    tipo TEXT NOT NULL, valor TEXT NOT NULL, nome TEXT NOT NULL, configuracao TEXT NOT NULL, motor TEXT, idioma TEXT NOT NULL,
    pasta TEXT, erro TEXT DEFAULT '', riscos INTEGER, em_revisao INTEGER);
CREATE TABLE IF NOT EXISTS revisoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, execucao INTEGER NOT NULL REFERENCES execucoes(id), risco TEXT NOT NULL,
    acao TEXT NOT NULL, classe TEXT, comentario TEXT DEFAULT '', data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS auditoria (
    planilha TEXT NOT NULL, n INTEGER NOT NULL, dados TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (planilha, n));
"""


def agora() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Banco:
    def __init__(self, caminho: Path):
        self.caminho = Path(caminho)
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as c:
            c.executescript(ESQUEMA)

    @contextmanager
    def _con(self):
        c = sqlite3.connect(self.caminho, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ---------------------------------------------------- execucoes
    def criar(self, tipo: str, valor: str, nome: str, configuracao: str, motor: str | None, idioma: str) -> int:
        with self._con() as c:
            return c.execute("INSERT INTO execucoes (criada, estado, tipo, valor, nome, configuracao, motor, idioma) VALUES (?, 'na_fila', ?, ?, ?, ?, ?, ?)",
                             (agora(), tipo, valor, nome, configuracao, motor, idioma)).lastrowid

    def execucao(self, i: int) -> dict | None:
        with self._con() as c:
            r = c.execute("SELECT * FROM execucoes WHERE id = ?", (i,)).fetchone()
        return dict(r) if r else None

    def execucoes(self) -> list[dict]:
        with self._con() as c:
            return [dict(r) for r in c.execute("SELECT * FROM execucoes ORDER BY id DESC")]

    def proxima(self) -> dict | None:
        with self._con() as c:
            r = c.execute("SELECT * FROM execucoes WHERE estado = 'na_fila' ORDER BY id LIMIT 1").fetchone()
        return dict(r) if r else None

    def posicao_na_fila(self, i: int) -> int:
        with self._con() as c:
            return c.execute("SELECT COUNT(*) FROM execucoes WHERE estado = 'na_fila' AND id <= ?", (i,)).fetchone()[0]

    def atualizar(self, i: int, **campos) -> None:
        nomes = ", ".join(f"{k} = ?" for k in campos)
        with self._con() as c:
            c.execute(f"UPDATE execucoes SET {nomes} WHERE id = ?", (*campos.values(), i))

    def marcar_interrompidas(self) -> None:
        """Ao reiniciar, o que estava rodando morreu junto com o processo."""
        with self._con() as c:
            c.execute("UPDATE execucoes SET estado = 'erro', erro = 'A aplicação foi reiniciada durante a execução.' WHERE estado = 'rodando'")

    # ---------------------------------------------------- revisao
    def revisar(self, execucao: int, risco: str, acao: str, classe: str | None, comentario: str) -> None:
        with self._con() as c:
            c.execute("INSERT INTO revisoes (execucao, risco, acao, classe, comentario, data) VALUES (?, ?, ?, ?, ?, ?)", (execucao, risco, acao, classe, comentario, agora()))

    def revisoes(self, execucao: int) -> dict[str, list[dict]]:
        """Por risco, da mais recente para a mais antiga."""
        out: dict[str, list[dict]] = {}
        with self._con() as c:
            for r in c.execute("SELECT * FROM revisoes WHERE execucao = ? ORDER BY id DESC", (execucao,)):
                out.setdefault(r["risco"], []).append(dict(r))
        return out

    # ---------------------------------------------------- auditoria
    def responder(self, planilha: str, n: int, dados: dict) -> None:
        with self._con() as c:
            c.execute("INSERT OR REPLACE INTO auditoria (planilha, n, dados, data) VALUES (?, ?, ?, ?)", (planilha, n, json.dumps(dados, ensure_ascii=False), agora()))

    def respostas(self, planilha: str) -> dict[int, dict]:
        with self._con() as c:
            return {r["n"]: json.loads(r["dados"]) for r in c.execute("SELECT n, dados FROM auditoria WHERE planilha = ?", (planilha,))}
