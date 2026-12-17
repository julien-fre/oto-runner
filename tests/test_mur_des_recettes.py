"""Une recette n'est plus coupée par le mur du transport (17/12/2026).

Le runner coupait chaque appel d'outil à 300 s ; une recette-code tourne jusqu'à son
`limits.max_seconds` (600 s au plus) côté backend. La recette longue de Pipecorn (run
c68f52fa) perdait ainsi ses lots `data_write` de 200 lignes en cours. Un appel de
recette reçoit désormais sa durée déclarée (sinon le plafond) plus une marge, et le bail
du travail est prolongé avant, le heartbeat ne battant qu'entre les tours.
"""
from __future__ import annotations

from oto_runner import mcp as M
from oto_runner.mcp import McpSession

_OK = {"jsonrpc": "2.0", "id": 1, "result": {
    "content": [{"type": "text", "text": '{"ok": true}'}],
    "structuredContent": {"ok": True}}}
_OCCUPE = {"error": {"data": {"code": "sandbox_busy", "retry_after_seconds": 10}}}


class _Rep:
    def __init__(self, corps: str, entetes=None):
        self.content = corps.encode()
        self.headers = entetes or {}


def _session(monkeypatch, reponses=None):
    """Une session dont le transport (`post_with_deadline`) note chaque mur et chaque
    timeout ; `reponses` = les réponses successives des `tools/call`."""
    import json
    vus: list[tuple[str, int, tuple]] = []
    reponses = list(reponses or [_OK])

    def _poster(url, *, json: dict, headers, timeout, wall_s):  # noqa: A002
        methode = json.get("method")
        vus.append((methode, wall_s, timeout))
        if methode == "initialize":
            return _Rep("{}", {"mcp-session-id": "s1"})
        if methode == "tools/list":
            return _Rep(_dump({"result": {"tools": [
                {"name": n, "inputSchema": {"type": "object", "properties": {"op": {}}}}
                for n in ("oto_recipe", "tulina_recipe", "data_rows")]}}))
        if methode == "tools/call":
            return _Rep(_dump(reponses.pop(0) if len(reponses) > 1 else reponses[0]))
        return _Rep("{}")

    _dump = json.dumps
    monkeypatch.setattr(M, "post_with_deadline", _poster)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    return McpSession(url="http://x", token="t"), vus


def _appels(vus):
    return [(mur, timeout) for m, mur, timeout in vus if m == "tools/call"]


def test_le_mur_d_une_recette_suit_sa_duree_declaree():
    assert M.mur_d_appel("data_rows", {}) == 300
    # `run` par slug : le corps n'est pas dans l'appel → le plafond backend + la marge.
    assert M.mur_d_appel("oto_recipe", {"op": "run", "slug": "x"}) == 600 + M.MARGE_RECETTE_S
    assert M.mur_d_appel("tulina_recipe", {"op": "run"}) == 600 + M.MARGE_RECETTE_S
    en_ligne = {"op": "test", "recipe": {"kind": "code", "limits": {"max_seconds": 480}}}
    assert M.mur_d_appel("oto_recipe", en_ligne) == 480 + M.MARGE_RECETTE_S
    # Jamais moins que l'ordinaire, jamais plus que le plafond + la marge.
    court = {"recipe": {"limits": {"max_seconds": 60}}}
    assert M.mur_d_appel("oto_recipe", court) == 300
    trop = {"recipe": {"limits": {"max_seconds": 5000}}}
    assert M.mur_d_appel("oto_recipe", trop) == 600 + M.MARGE_RECETTE_S
    for faux in ("480", True, -1, None):
        assert M.mur_d_appel("oto_recipe", {"recipe": {"limits": {"max_seconds": faux}}}) \
            == 600 + M.MARGE_RECETTE_S


def test_la_marge_couvre_la_borne_de_dernier_recours_du_backend():
    # backend `_borne_s` : max_seconds + 5 (grâce du pont) + 15 (marge) + 30 (ferme)
    assert M.MARGE_RECETTE_S > 5 + 15 + 30


def test_un_appel_de_recette_porte_son_mur_puis_l_ordinaire_revient(monkeypatch):
    s, vus = _session(monkeypatch)
    s.call("oto_recipe", {"op": "run", "slug": "pipecorn"})
    s.call("data_rows", {"op": "x"})
    (mur_r, to_r), (mur_o, to_o) = _appels(vus)
    assert mur_r == 690 and to_r[1] == 690   # le read timeout suit le mur
    assert mur_o == 300 and to_o == M._TIMEOUT


def test_le_bail_est_prolonge_avant_l_appel_de_recette_seulement(monkeypatch):
    s, vus = _session(monkeypatch)
    prolonge: list[tuple[int, int]] = []
    s.prolonger = lambda sec: prolonge.append((sec, len(_appels(vus))))
    s.call("data_rows", {"op": "x"})
    assert prolonge == []
    s.call("oto_recipe", {"op": "run", "slug": "pipecorn"})
    # Prolongé AVANT le POST de la recette (1 appel déjà parti : data_rows).
    assert prolonge == [(690 + M.MARGE_BAIL_S, 1)]


def test_chaque_rejeu_du_bac_occupe_reprolonge(monkeypatch):
    s, vus = _session(monkeypatch, [_OCCUPE, _OK])
    prolonge: list[int] = []
    s.prolonger = prolonge.append
    _, is_error, _ = s.call("oto_recipe", {"op": "run", "slug": "x"})
    assert not is_error
    assert prolonge == [690 + M.MARGE_BAIL_S] * 2
    assert [m for m, _ in _appels(vus)] == [690, 690]


def test_un_echec_de_prolongation_n_empeche_pas_l_appel(monkeypatch):
    s, vus = _session(monkeypatch)

    def _echoue(sec):
        raise RuntimeError("502")

    s.prolonger = _echoue
    _, is_error, _ = s.call("oto_recipe", {"op": "run", "slug": "x"})
    assert not is_error and len(_appels(vus)) == 1


def test_un_recipe_timeout_n_est_pas_rejoue(monkeypatch):
    """Le refus net du backend : la recette a tourné jusqu'à sa borne. La rejouer
    (comme un timeout transitoire) la referait en entier."""
    from oto_runner import agent_runtime
    from oto_runner.agent_runtime import AgentSpec

    monkeypatch.setattr(agent_runtime.time, "sleep", lambda s: None)
    appels: list[str] = []

    class _T:
        def call(self, name, arguments):
            appels.append(name)
            return ("recipe_timeout: The code recipe did not return its receipt within "
                    "640 s", True, ())

    spec = AgentSpec(system="s", tools=frozenset({"oto_recipe"}))
    _, erreur, panne, _ = agent_runtime.execute_tool(
        spec, _T(), agent_runtime.ToolCall(id="t0", name="oto_recipe", arguments={}))
    assert erreur and not panne and appels == ["oto_recipe"]


def test_la_reouverture_de_session_garde_le_mur_ordinaire(monkeypatch):
    perdue = {"error": {"code": -32600, "message": "Session not found"}}
    s, vus = _session(monkeypatch, [perdue, _OK])
    vus.clear()
    _, is_error, _ = s.call("oto_recipe", {"op": "run", "slug": "x"})
    assert not is_error
    assert [(m, mur) for m, mur, _ in vus if m != "tools/list"] == [
        ("tools/call", 690), ("initialize", 300), ("notifications/initialized", 300),
        ("tools/call", 690)]
