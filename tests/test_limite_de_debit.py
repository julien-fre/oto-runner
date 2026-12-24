"""Le 429 du proxy (limite de débit par IP, partagée par toute la box) s'ATTEND au
transport, pour tous les appels ; un 429 qui nomme un code reste une décision du backend.

22/12/2026 : des agents de la ferme mouraient sur « règlement du tour N refusé (429 : ) …
sortirait du budget » — un 429 au corps vide de Caddy, lu comme un budget épuisé.
"""
from __future__ import annotations

import json

import pytest

from oto_runner import backend as backend_mod
from oto_runner import debit, mcp as mcp_mod, worker
from oto_runner.backend import Backend, BackendError


class _Rep:
    def __init__(self, status=200, corps=None, retry_after=None):
        self.status_code = status
        self.content = b"" if corps is None else json.dumps(corps).encode()
        self.text = self.content.decode()
        self.headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
        self.encoding = "utf-8"

    def json(self):
        if not self.content:
            raise ValueError("corps vide")
        return json.loads(self.content)


def _proxy(retry_after=None):
    return _Rep(429, None, retry_after)


@pytest.fixture
def dodo(monkeypatch):
    dormi = []
    monkeypatch.setattr(debit.time, "sleep", dormi.append)
    return dormi


def _poste(monkeypatch, reponses):
    vu = []

    def faux(url, **kw):
        vu.append(url)
        return reponses.pop(0)
    monkeypatch.setattr(backend_mod, "post_with_deadline", faux)
    return vu


def test_le_refus_du_proxy_se_reconnait():
    assert debit.refus_du_proxy(_proxy())
    sse = _Rep(429, None)
    sse.content = b'event: message\ndata: {"jsonrpc": "2.0", "error": {"code": "sandbox_busy"}}\n'
    assert not debit.refus_du_proxy(sse), "un refus du backend encadré en SSE n'est pas le proxy"
    assert not debit.refus_du_proxy(_Rep(429, {"error": "daily_spend_limit"}))
    assert not debit.refus_du_proxy(_Rep(429, {"jsonrpc": "2.0", "error": {}}))
    assert not debit.refus_du_proxy(_Rep(200, {}))


def test_le_backend_attend_le_proxy_et_l_appel_passe(monkeypatch, dodo):
    vu = _poste(monkeypatch, [_proxy(), _proxy(1), _proxy(45), _proxy(),
                              _Rep(200, {"ok": True})])
    b = Backend(base="https://x", token="t")
    assert b.meter(9, 25, {"model": "m"}) == {"ok": True}
    assert len(vu) == 5
    assert dodo == [5, 10, 45, 30], "Retry-After respecté quand il est plus long"


def test_un_proxy_qui_dure_rend_un_429_sans_code(monkeypatch, dodo):
    _poste(monkeypatch, [_proxy() for _ in range(50)])
    b = Backend(base="https://x", token="t")
    with pytest.raises(BackendError) as e:
        b.extend(9)
    assert e.value.status == 429 and e.value.code is None
    assert 60 < sum(dodo) <= debit.PATIENCE_S < worker._LEASE_S


def test_un_429_du_backend_ne_s_attend_pas(monkeypatch, dodo):
    vu = _poste(monkeypatch, [_Rep(429, {"error": "daily_spend_limit", "message": "stop"})])
    b = Backend(base="https://x", token="t")
    with pytest.raises(BackendError) as e:
        b.reserve(9, 0, 100)
    assert e.value.code == "daily_spend_limit"
    assert len(vu) == 1 and dodo == []


class _File:
    def __init__(self, erreur):
        self.erreur, self.vu = erreur, 0

    def meter(self, job_id, tour, usage):
        self.vu += 1
        raise self.erreur


def test_apres_l_attente_le_deroule_ne_parle_pas_de_budget():
    f = _File(BackendError("/api/me/runner/jobs → 429 : ", status=429))
    with pytest.raises(RuntimeError, match="limite de débit") as e:
        worker._mesureur(f, {"id": 9, "meter_usage": True})(25, {}, "m")
    assert "budget" not in str(e.value)
    assert f.vu == 1, "le transport a déjà attendu : pas de rejeu en plus"


def test_un_refus_nomme_parle_toujours_de_budget():
    f = _File(BackendError("stop", status=429, code="daily_spend_limit"))
    with pytest.raises(RuntimeError, match="budget"):
        worker._mesureur(f, {"id": 9, "meter_usage": True})(25, {}, "m")


def _client_mcp(monkeypatch, reponses):
    vu = []

    def faux(url, **kw):
        vu.append(kw["json"].get("method"))
        return reponses.pop(0)
    monkeypatch.setattr(mcp_mod, "_post_brut", faux)
    c = mcp_mod.McpSession.__new__(mcp_mod.McpSession)
    c.url, c.token, c.session, c.org = "https://x/mcp", "t", None, None
    c._mur_s, c._lire_s = mcp_mod.MUR_APPEL_S, 30
    return c, vu


def test_le_client_mcp_attend_le_proxy(monkeypatch, dodo):
    ok = _Rep(200, {"jsonrpc": "2.0", "id": 1, "result": {"content": []}})
    c, vu = _client_mcp(monkeypatch, [_proxy(), ok])
    assert c._post({"method": "tools/call", "id": 1})["result"] == {"content": []}
    assert vu == ["tools/call", "tools/call"] and dodo == [5]


def test_au_dela_de_la_patience_le_429_remonte_au_client_mcp(monkeypatch, dodo):
    c, vu = _client_mcp(monkeypatch, [_proxy() for _ in range(50)])
    c._post({"method": "tools/call", "id": 1})
    assert 60 < sum(dodo) <= debit.PATIENCE_S and len(vu) == len(dodo) + 1
