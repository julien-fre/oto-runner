"""Une limite de débit (HTTP 429) ne perd plus un travail de RECETTE (22/12/2026).

Le travail 137367 (org 554) : `run_start` refusé en 429 au corps vide, lu comme une
réponse « sans run_id » ; le travail conclu en échec — `complete` refusé en 429 lui
aussi — est resté réservé jusqu'à l'expiration de son bail, puis il est mort sur son
unique tentative. Ce banc tient :
- un 429 AVANT la recette (bail, ouverture de session, `run_start`, `bind_run`, la
  route sans code nommé) REPORTE le travail (`op=defer`), `Retry-After` d'abord, sinon
  le recul borné des reports ;
- un 429 APRÈS la recette (`run_finish`, `complete`) se rejoue, bail prolongé, jusqu'à
  `PATIENCE_RAPPORT_S` — la recette, elle, n'est JAMAIS rejouée ;
- la patience est bornée : épuisée, le refus se dit, rien n'est rejoué ;
- le MCP lève `McpTropDeRequetes` sur un 429 d'appel direct.
"""
from __future__ import annotations

import pytest
import requests

import oto_runner.mcp as M
from oto_runner import conclusion, recette
from oto_runner import worker as W
from oto_runner.backend import BackendError
from oto_runner.mcp import McpSession, McpTropDeRequetes


def _job(**surcharges):
    job = {"id": 137367, "kind": "start", "attempts": 1, "delegated_token": "oto_jeton",
           "payload": {"org_id": 554, "project_id": None, "label": "planifié — à prendre",
                       "model_family": "recette",
                       "recipe": {"slug": "a-prendre", "scope": "org"}}}
    job.update(surcharges)
    return job


def _bd(status=429, code=None, retry_after=None):
    return BackendError(f"/api/me/runner/jobs → {status} : ", status=status, code=code,
                        retry_after=retry_after)


class _File:
    """La file ET la route : chaque verbe peut être refusé N fois (`refus[verbe]`)."""

    def __init__(self, refus=None, reponse=None):
        self.gestes: list = []
        self.refus = {k: list(v) for k, v in (refus or {}).items()}
        self.reponse = reponse or {"receipt": {"stopped": None, "rows_built": 3}}

    def _geste(self, nom, *args):
        self.gestes.append((nom, *args))
        file = self.refus.get(nom)
        if file:
            raise file.pop(0)

    def extend(self, job_id, lease_seconds=600):
        self._geste("extend", job_id, lease_seconds)

    def bind_run(self, job_id, run_id):
        self._geste("bind_run", job_id, run_id)

    def run_recipe(self, corps, *, token, org, run=None, wall_s=900):
        self._geste("run_recipe", corps)
        return self.reponse

    def defer(self, job_id, retry_after, reason):
        self._geste("defer", job_id, retry_after, reason)
        return {"ok": True}

    def complete(self, job_id, ok, error=None, run_id=None, result=None):
        self._geste("complete", job_id, ok, error, run_id, result)
        return {"ok": True}

    def noms(self):
        return [g[0] for g in self.gestes]


class _Mcp:
    def __init__(self, refus=None, **kw):
        self.kw = kw
        self.appels: list = []
        self.refus = {k: list(v) for k, v in (refus or {}).items()}

    def outil(self, nom, args=None):
        self.appels.append((nom, args))
        file = self.refus.get(nom)
        if file:
            raise file.pop(0)
        return {"run_id": "run-1"} if nom == "run_start" else {}

    def fermer(self):
        pass


@pytest.fixture
def pauses(monkeypatch):
    vues: list = []
    monkeypatch.setattr(conclusion.time, "sleep", vues.append)
    return vues


def _monter(monkeypatch, mcp_refus=None, ouverture=None):
    vus: list = []

    def _fabrique(**kw):
        if ouverture is not None:
            raise ouverture
        m = _Mcp(refus=mcp_refus, **kw)
        vus.append(m)
        return m

    monkeypatch.setattr(W, "McpSession", _fabrique)
    return vus


def _trop(retry_after=None):
    return McpTropDeRequetes("run_start → 429 (limite de débit) : {}", retry_after)


# ── AVANT la recette : reporté ─────────────────────────────────────────────────

def test_run_start_en_429_reporte_le_travail(monkeypatch, pauses):
    """Le cas du 22/12 : rien n'a tourné, le travail retourne à la file."""
    mcps = _monter(monkeypatch, mcp_refus={"run_start": [_trop()]})
    f = _File()
    W._traiter(f, _job(), recette)
    assert f.noms() == ["extend", "defer"]
    _, job_id, attente, raison = f.gestes[-1]
    assert job_id == 137367 and attente == recette.ATTENTE_PAR_DEFAUT_S
    assert raison.startswith("rate_limited")
    assert "run_recipe" not in f.noms() and "complete" not in f.noms()
    # Aucun run ouvert : rien à clore.
    assert [a[0] for a in mcps[0].appels] == ["run_start"]


def test_le_retry_after_du_429_prime(monkeypatch, pauses):
    _monter(monkeypatch, mcp_refus={"run_start": [_trop(retry_after=17)]})
    f = _File()
    W._traiter(f, _job(), recette)
    assert f.gestes[-1][0] == "defer" and f.gestes[-1][2] == 17


@pytest.mark.parametrize("reports,attente", [(1, 60), (3, 240), (4, 300), (40, 300)])
def test_le_recul_du_429_est_celui_des_reports_et_reste_borne(monkeypatch, pauses,
                                                              reports, attente):
    _monter(monkeypatch, mcp_refus={"run_start": [_trop()]})
    job = _job()
    job["payload"]["_reports"] = reports
    f = _File()
    W._traiter(f, job, recette)
    assert f.gestes[-1][2] == attente <= recette.ATTENTE_INDISPONIBLE_MAX_S


def test_le_bail_en_429_reporte_sans_ouvrir_de_session(monkeypatch, pauses):
    mcps = _monter(monkeypatch)
    f = _File(refus={"extend": [_bd()]})
    W._traiter(f, _job(), recette)
    assert f.noms() == ["extend", "defer"]
    assert mcps == []


def test_l_ouverture_de_session_en_429_reporte(monkeypatch, pauses):
    _monter(monkeypatch, ouverture=McpTropDeRequetes("initialize MCP → 429", 9))
    f = _File()
    W._traiter(f, _job(), recette)
    assert f.noms() == ["extend", "defer"] and f.gestes[-1][2] == 9


def test_bind_run_en_429_clot_le_run_bloque_et_reporte(monkeypatch, pauses):
    mcps = _monter(monkeypatch)
    f = _File(refus={"bind_run": [_bd()]})
    W._traiter(f, _job(), recette)
    assert f.noms() == ["extend", "bind_run", "defer"]
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "blocked" and fin["note"].startswith("deferred: rate_limited")


def test_la_route_en_429_sans_code_reporte(monkeypatch, pauses):
    _monter(monkeypatch)
    f = _File(refus={"run_recipe": [_bd(code=None, retry_after=12)]})
    W._traiter(f, _job(), recette)
    assert f.noms() == ["extend", "bind_run", "run_recipe", "defer"]
    assert f.gestes[-1][2] == 12


def test_un_429_qui_nomme_un_autre_code_reste_un_echec(monkeypatch, pauses):
    """`daily_spend_limit` : un refus métier, nommé — jamais reporté en boucle."""
    _monter(monkeypatch)
    f = _File(refus={"run_recipe": [_bd(code="daily_spend_limit")]})
    with pytest.raises(recette.RecetteRefusee, match="daily_spend_limit"):
        W._traiter(f, _job(), recette)
    assert "defer" not in f.noms()


def test_le_report_refuse_en_429_se_rejoue(monkeypatch, pauses):
    _monter(monkeypatch, mcp_refus={"run_start": [_trop()]})
    f = _File(refus={"defer": [_bd(), _bd(retry_after=3)]})
    W._traiter(f, _job(), recette)
    assert f.noms().count("defer") == 3
    assert pauses == [5, 3]


def test_un_autre_refus_avant_la_recette_reste_un_echec(monkeypatch, pauses):
    _monter(monkeypatch, mcp_refus={"run_start": [RuntimeError("run_start : 500")]})
    f = _File()
    with pytest.raises(RuntimeError, match="500"):
        W._traiter(f, _job(), recette)
    assert "defer" not in f.noms()


# ── APRÈS la recette : le rapport se rejoue, jamais la recette ─────────────────

def test_complete_en_429_se_rejoue_sans_rejouer_la_recette(monkeypatch, pauses):
    _monter(monkeypatch)
    f = _File(refus={"complete": [_bd(), _bd(retry_after=7)]})
    W._traiter(f, _job(), recette)
    noms = f.noms()
    assert noms.count("run_recipe") == 1
    assert noms.count("complete") == 3
    assert pauses == [5, 7]
    # Le bail (BAIL_S, posé au départ) couvre encore les attentes : aucun `extend`, qui
    # le raccourcirait.
    prolongations = [g for g in f.gestes[noms.index("complete"):] if g[0] == "extend"]
    assert prolongations == []
    _, _, ok, _, run_id, res = [g for g in f.gestes if g[0] == "complete"][-1]
    assert ok is True and run_id == "run-1" and res["outcome"] == "done"


def test_run_finish_en_429_se_rejoue(monkeypatch, pauses):
    mcps = _monter(monkeypatch, mcp_refus={"run_finish": [_trop(retry_after=2)]})
    f = _File()
    W._traiter(f, _job(), recette)
    assert [a[0] for a in mcps[0].appels].count("run_finish") == 2
    assert f.noms().count("run_recipe") == 1 and f.noms()[-1] == "complete"
    assert pauses == [2]


def test_la_patience_du_rapport_est_bornee(monkeypatch, pauses):
    """Un 429 sans fin : la patience s'épuise, le refus se dit, rien n'est rejoué et
    rien ne lève (le run est clos, le résultat au journal)."""
    _monter(monkeypatch)
    f = _File(refus={"complete": [_bd() for _ in range(200)]})
    W._traiter(f, _job(), recette)
    assert sum(pauses) == recette.PATIENCE_RAPPORT_S
    assert max(pauses) <= conclusion.RECUL_RAPPORT_S[-1]
    assert f.noms().count("run_recipe") == 1


def test_la_patience_s_arrete_avant_la_fin_du_bail(pauses):
    """Le bail ne se prolonge plus (l'`extend` est refusé en 429 lui aussi) : l'attente
    s'arrête avant son échéance connue, jamais au-delà — et le refus remonte."""
    maintenant = [1000.0]

    def horloge():
        return maintenant[0]

    def dormir(s):
        pauses.append(s)
        maintenant[0] += s

    class _F:
        def extend(self, job_id, lease_seconds=600):
            raise _bd()

    tenu = conclusion.RunEnCours(fin_du_bail=1000.0 + 40)

    def geste():
        raise _bd()

    with pytest.raises(BackendError):
        conclusion.avec_patience(geste, patience_s=300, file=_F(), job_id=1, tenu=tenu,
                                 dormir=dormir, horloge=horloge)
    assert sum(pauses) <= 40 - conclusion._GARDE_BAIL_S
    assert pauses == [5, 10, 15]


def test_une_prolongation_reussie_repousse_l_echeance(pauses):
    class _F:
        def __init__(self):
            self.baux = []

        def extend(self, job_id, lease_seconds=600):
            self.baux.append(lease_seconds)

    f, tenu, essais = _F(), conclusion.RunEnCours(fin_du_bail=0.0), []

    def geste():
        essais.append(1)
        if len(essais) < 3:
            raise _bd()
        return "ok"

    assert conclusion.avec_patience(geste, patience_s=300, file=f, job_id=1,
                                    tenu=tenu) == "ok"
    # Le premier `extend` recule le bail échu ; le second ne le reculerait pas : omis.
    assert f.baux == [300 + 120] and tenu.fin_du_bail > 0


def test_un_bail_encore_long_n_est_pas_raccourci(pauses):
    """Après une recette courte, le bail tient encore ~1000 s : aucun `extend` (il
    POSERAIT le bail à maintenant + patience, donc le raccourcirait)."""
    import time as _t

    class _F:
        def __init__(self):
            self.baux = []

        def extend(self, job_id, lease_seconds=600):
            self.baux.append(lease_seconds)

    f, essais = _F(), []
    tenu = conclusion.RunEnCours(fin_du_bail=_t.monotonic() + 1000)

    def geste():
        essais.append(1)
        if len(essais) < 3:
            raise _bd()
        return "ok"

    assert conclusion.avec_patience(geste, patience_s=300, file=f, job_id=1,
                                    tenu=tenu) == "ok"
    assert f.baux == [] and pauses == [5, 10]


def test_un_retry_after_demesure_est_ramene_a_la_borne(pauses):
    essais = []

    def geste():
        essais.append(1)
        if len(essais) == 1:
            raise _bd(retry_after=3600)
        return "ok"

    assert conclusion.avec_patience(geste, patience_s=300) == "ok"
    assert pauses == [conclusion.RECUL_RAPPORT_S[-1]]


def test_sans_patience_un_429_leve_tout_de_suite(pauses):
    def geste():
        raise _bd()

    with pytest.raises(BackendError):
        conclusion.avec_patience(geste, patience_s=0)
    assert pauses == []


def test_l_echec_d_une_recette_rend_son_complete_avec_patience(monkeypatch, pauses, tmp_path):
    """Le chemin d'échec commun (`en_echec`) d'un travail de recette rejoue son
    `complete` refusé en 429 ; celui d'un travail de modèle n'attend pas."""
    monkeypatch.chdir(tmp_path)
    _monter(monkeypatch, mcp_refus={"run_start": [RuntimeError("run_start : 500")]})
    f = _File(refus={"complete": [_bd()]})
    W._un_travail(f, _job(), recette, file=f)
    assert f.noms().count("complete") == 2 and pauses == [5]


# ── le transport MCP : un 429 n'est plus un succès vide ────────────────────────

def _reponse(status, corps=b"", entetes=None):
    r = requests.Response()
    r.status_code = status
    r._content = corps
    for k, v in (entetes or {}).items():
        r.headers[k] = v
    return r


def _session(monkeypatch, appel):
    def _post(url, **kw):
        methode = (kw.get("json") or {}).get("method")
        if methode in ("initialize", "notifications/initialized"):
            return _reponse(200, b'{"jsonrpc":"2.0","id":1,"result":{}}',
                            {"mcp-session-id": "s1"})
        return appel

    monkeypatch.setattr(M, "post_with_deadline", _post)
    s = McpSession(url="http://x", token="t")
    s._props = {"run_start": set()}
    return s


def test_un_appel_direct_en_429_leve_avec_son_retry_after(monkeypatch):
    s = _session(monkeypatch, _reponse(429, b"", {"Retry-After": "11"}))
    monkeypatch.setattr(s, "_declares", lambda name: set())
    with pytest.raises(McpTropDeRequetes) as e:
        s.outil("run_start", {"label": "x"})
    assert e.value.status == 429 and e.value.retry_after == 11


def test_un_appel_direct_en_200_ne_leve_pas(monkeypatch):
    s = _session(monkeypatch, _reponse(
        200, b'{"jsonrpc":"2.0","id":2,"result":{"structuredContent":{"run_id":"r"}}}'))
    monkeypatch.setattr(s, "_declares", lambda name: set())
    assert s.outil("run_start", {})["run_id"] == "r"


def test_l_ouverture_en_429_leve_apres_ses_trois_essais(monkeypatch):
    """Les trois essais espacés de l'ouverture restent (tous les workers en vivent) ;
    un 429 jusqu'au dernier est NOMMÉ au lieu d'un « sans session id » muet."""
    import time
    envois, pauses = [], []

    def _post(url, **kw):
        envois.append(kw)
        return _reponse(429, b"", {"Retry-After": "abc"})

    monkeypatch.setattr(M, "post_with_deadline", _post)
    monkeypatch.setattr(time, "sleep", pauses.append)
    with pytest.raises(McpTropDeRequetes) as e:
        McpSession(url="http://x", token="t")
    assert len(envois) == 3 and pauses == [5, 10, 15] and e.value.retry_after is None
