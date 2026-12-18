"""Le travail RECETTE : une recette publiée jouée sans modèle (`oto_runner/recette.py`).

Ce que ce banc tient :
- le reçu décide de l'issue (`done` / `partial`), un refus HTTP fait `failed` nommé ;
- un travail re-réservé n'appelle JAMAIS la recette une seconde fois ;
- le bail est prolongé AVANT l'appel, le run est ouvert, lié, clos ;
- l'appel part au nom du jeton délégué, avec l'org et le run en en-têtes ;
- le worker de recettes n'a besoin d'aucun provider ni d'aucune clé de modèle.
"""
from __future__ import annotations

import pytest

from oto_runner import recette
from oto_runner import worker as W
from oto_runner.backend import Backend, BackendError


class _FauxMcp:
    def __init__(self, **kw):
        self.kw = kw
        self.appels: list = []

    def outil(self, nom, args=None):
        self.appels.append((nom, args))
        if nom == "run_start":
            return {"run_id": "run-42"}
        return {}

    def fermer(self):
        pass


class _FauxBackend:
    """La file ET la route des recettes : note chaque geste, dans l'ordre."""

    def __init__(self, reponse=None, refus: BackendError | None = None):
        self.gestes: list = []
        self.reponse = reponse if reponse is not None else {"receipt": {"stopped": None}}
        self.refus = refus

    def extend(self, job_id, lease_seconds=600):
        self.gestes.append(("extend", job_id, lease_seconds))

    def bind_run(self, job_id, run_id):
        self.gestes.append(("bind_run", job_id, run_id))

    def run_recipe(self, corps, *, token, org, run=None, wall_s=900):
        self.gestes.append(("run_recipe", corps, token, org, run, wall_s))
        if self.refus:
            raise self.refus
        return self.reponse

    def complete(self, job_id, ok, error=None, run_id=None, result=None):
        self.gestes.append(("complete", job_id, ok, error, run_id, result))
        return {}

    def noms(self):
        return [g[0] for g in self.gestes]


def _job(**surcharges):
    job = {"id": 11, "kind": "start", "attempts": 1, "delegated_token": "oto_jeton-du-porteur",
           "payload": {"org_id": 196, "project_id": None, "label": "planifié — recette tam",
                       "model_family": "recette",
                       "recipe": {"slug": "tam", "version": 3, "scope": "org",
                                  "params": {"q": "x"}, "datastore": 1771}}}
    job.update(surcharges)
    return job


@pytest.fixture
def mcps(monkeypatch):
    vus: list = []

    def _fabrique(**kw):
        m = _FauxMcp(**kw)
        vus.append(m)
        return m

    monkeypatch.setattr(W, "McpSession", _fabrique)
    return vus


def test_une_recette_au_bout_conclut_done(mcps):
    b = _FauxBackend({"receipt": {"stopped": None, "rows_built": 12, "items_seen": 40}})
    W._traiter(b, _job(), recette)
    # Le bail AVANT l'appel, le run lié avant l'appel, la conclusion à la fin.
    assert b.noms() == ["extend", "bind_run", "run_recipe", "complete"]
    assert b.gestes[0] == ("extend", 11, recette.BAIL_S)
    _, corps, jeton, org, run, wall = b.gestes[2]
    assert corps == {"op": "run", "slug": "tam", "scope": "org", "version": 3,
                     "params": {"q": "x"}, "datastore": 1771}
    assert "_run_id" not in corps, "le run part en en-tête X-Oto-Run, jamais dans le corps"
    assert (jeton, org, run, wall) == ("oto_jeton-du-porteur", 196, "run-42", recette.ECHEANCE_S)
    _, _, ok, err, run_id, res = b.gestes[3]
    assert ok is True and err is None and run_id == "run-42"
    assert res["outcome"] == "done" and res["recipe_receipt"]["rows_built"] == 12
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "done" and "rows_built 12" in fin["note"]
    # La session porte le jeton DÉLÉGUÉ, pas le secret du worker.
    assert mcps[0].kw["token"] == "oto_jeton-du-porteur"


def test_une_borne_atteinte_conclut_partial(mcps):
    b = _FauxBackend({"receipt": {"stopped": "max_pages", "rows_built": 50, "resume": "tok"}})
    W._traiter(b, _job(), recette)
    _, _, ok, _, _, res = b.gestes[-1]
    assert ok is True and res["outcome"] == "partial"
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "partial" and "max_pages" in fin["note"]


def test_un_recu_en_echec_conclut_le_travail_en_echec(mcps):
    b = _FauxBackend({"receipt": {"stopped": "invalid_input", "error": "unrecognized field(s): q",
                                  "rows_built": 0}})
    W._traiter(b, _job(), recette)
    _, _, ok, erreur, _, res = b.gestes[-1]
    assert ok is False and res["outcome"] == "failed"
    assert "invalid_input" in erreur and "unrecognized" in erreur
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "failed"


def test_une_reponse_sans_recu_n_est_jamais_un_succes(mcps):
    """Sans reçu, rien ne dit ce que la recette a fait : le travail ne conclut pas
    `done`, il lève en nommant le manque (le chemin d'échec commun le conclut)."""
    b = _FauxBackend({"rows": []})
    with pytest.raises(recette.RecetteRefusee, match="recipe_receipt_missing"):
        W._traiter(b, _job(), recette)
    assert "complete" not in b.noms()


def test_le_bail_depasse_l_echeance_de_l_appel():
    """L'appel est synchrone : le bail doit survivre à l'échéance murale, sinon un autre
    worker re-réserve le travail avant sa conclusion."""
    assert recette.BAIL_S > recette.ECHEANCE_S
    assert recette.BAIL_S <= 3600, "le serveur borne un bail à 3600 s"


def test_un_refus_de_la_route_echoue_en_nommant_son_code(mcps):
    b = _FauxBackend(refus=BackendError("/api/me/recipes → 409 : pas publiée",
                                        status=409, code="recipe_not_published"))
    with pytest.raises(recette.RecetteRefusee) as e:
        W._traiter(b, _job(), recette)
    assert "recipe_not_published" in str(e.value)
    assert "complete" not in b.noms(), "l'échec se conclut par le chemin commun (en_echec)"


def test_un_echec_passe_par_la_conclusion_commune(mcps, tmp_path, monkeypatch):
    """`_un_travail` rattrape l'échec : run clos `failed`, travail rendu en échec."""
    monkeypatch.setenv("OTO_RUNNER_PASSAGES_DIR", str(tmp_path))
    b = _FauxBackend(refus=BackendError("x", status=500, code="boom"))
    W._un_travail(b, _job(), recette, file=b)
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "failed"
    _, _, ok, err, run_id, _ = b.gestes[-1]
    assert ok is False and "boom" in err and run_id == "run-42"


@pytest.mark.parametrize("reprise", [{"attempts": 2}, {"run_id": "run-ancien"}])
def test_un_travail_re_reserve_n_est_jamais_rejoue(mcps, reprise):
    b = _FauxBackend()
    with pytest.raises(recette.RecetteNonRejouee) as e:
        W._traiter(b, _job(**reprise), recette)
    assert "recipe_job_not_replayed" in str(e.value)
    assert "run_recipe" not in b.noms() and "extend" not in b.noms()


def test_un_run_lie_d_avant_est_rendu_pour_etre_clos(mcps):
    """La tentative précédente a ouvert un run : il se clôt en échec par en_echec."""
    tenu = W.RunEnCours()
    with pytest.raises(recette.RecetteNonRejouee):
        W._traiter(_FauxBackend(), _job(attempts=2, run_id="run-ancien"), recette, tenu=tenu)
    assert tenu.run_id == "run-ancien" and tenu.mcp is not None


def test_un_worker_de_modele_refuse_une_recette(mcps):
    with pytest.raises(recette.RecetteHorsMode):
        W._traiter(_FauxBackend(), _job(), object())
    assert mcps == [], "rien n'est ouvert avant le refus"


def test_un_worker_de_recettes_refuse_un_travail_d_agent(mcps):
    job = _job()
    job["payload"] = {"org_id": 196, "procedure": "veille", "input": "fais"}
    with pytest.raises(recette.TravailNonRecette):
        W._traiter(_FauxBackend(), job, recette)
    assert mcps == []


def test_le_mode_recette_demarre_sans_provider_ni_cle(monkeypatch):
    """`OTO_RUNNER_DEPOT=recette` : `main` n'appelle jamais `get_provider`, ne vérifie
    aucune clé, et réserve avec le dépôt `recette`."""
    monkeypatch.setenv("OTO_RUNNER_ARMED", "1")
    monkeypatch.setenv(recette.ENV_DEPOT, recette.DEPOT)
    monkeypatch.setenv("OTO_WORKER_SECRET", "otow_secret-du-worker")
    monkeypatch.setattr(W, "get_provider",
                        lambda: pytest.fail("un worker de recettes n'a pas de provider"))
    monkeypatch.setattr(W, "_verifier_cle_au_demarrage",
                        lambda *a: pytest.fail("aucune clé de modèle à vérifier"))
    monkeypatch.setattr(W.journal, "preparer", lambda: "/tmp")
    claims: list = []

    def _claim(self, **kw):
        claims.append(kw)
        W._arret_demande = True     # un tour, puis on sort
        return None

    monkeypatch.setattr(Backend, "claim", _claim)
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    monkeypatch.setattr(W.signal, "signal", lambda *a: None)
    monkeypatch.setattr(W, "_arret_demande", False)
    W.main()
    assert claims == [{"lease_seconds": recette.BAIL_S, "depot": recette.DEPOT}]


def test_le_run_part_en_en_tete(monkeypatch):
    """`run_recipe` pose X-Oto-Org et X-Oto-Run, le jeton délégué, et une échéance longue."""
    monkeypatch.setenv("OTO_TOKEN", "secret")
    b = Backend(base="https://exemple.invalide")
    vu = {}

    class _R:
        status_code, content = 200, b'{"receipt": {}}'

        def json(self):
            return {"receipt": {}}

    def _reseau(chemin, fn, **kw):
        vu["chemin"], vu["kw"] = chemin, kw
        return _R()

    monkeypatch.setattr(b, "_reseau", _reseau)
    b.run_recipe({"op": "run", "slug": "tam"}, token="delegue", org=196, run="run-9", wall_s=900)
    h = vu["kw"]["headers"]
    assert vu["chemin"] == "/api/me/recipes"
    assert h["Authorization"] == "Bearer delegue" and h["X-Oto-Org"] == "196"
    assert h["X-Oto-Run"] == "run-9"
    assert vu["kw"]["wall_s"] == 900 and vu["kw"]["timeout"] == (10, 900)


@pytest.mark.parametrize("arret,issue", [(None, "done"), ("", "done"), ("end", "done"),
                                         ("max_units", "partial"), ("max_pages", "partial"),
                                         ("mapping_drift", "failed")])
def test_issue_du_recu(arret, issue):
    assert recette.issue_du_recu({"stopped": arret}) == issue


def test_un_recu_qui_porte_une_erreur_est_un_echec():
    """Vu en e2e local : `invalid_input` (arguments refusés, non rejouable) sortait `partial`."""
    assert recette.issue_du_recu({"stopped": "invalid_input", "error": "unrecognized field"}) == "failed"
    assert recette.issue_du_recu({"stopped": "call_refused", "error": "x"}) == "failed"


@pytest.mark.parametrize("recu", [
    # Le code a LEVÉ (`harness_pont` : `{ok: False, error: <trace>}`) : aucun arrêt posé.
    {"ok": False, "stopped": None, "error": "Traceback…\nKeyError: 'mrr'", "done": False},
    # Refusé avant tout appel : un outil cité hors de la liste du travail.
    {"ok": False, "stopped": None, "code": "tool_not_in_job", "error": "tool_not_in_job: …",
     "done": False},
    # `ok: False` sans message : un échec quand même, jamais un `done`.
    {"ok": False, "stopped": None, "done": False},
])
def test_une_recette_code_qui_leve_est_un_echec(recu):
    """Une recette-code qui lève rend `error` avec `stopped` None — elle sortait `done`,
    le travail conclu en succès, aucune alerte (19/12/2026 : une recette-code dont un
    appel était refusé `tool_not_in_job`, sans `try`, close `done`)."""
    assert recette.issue_du_recu(recu) == "failed"


def test_un_recu_trop_gros_est_partiel():
    """`receipt_too_large` (`recipes/code.py`) : le code est allé au bout, ses écritures
    sont faites, seul son `result` est trop gros pour le reçu — pas un échec."""
    recu = {"ok": False, "stopped": None, "done": False,
            "error": "receipt_too_large: the recipe returned more than 20000 characters"}
    assert recette.issue_du_recu(recu) == "partial"


def test_un_travail_dont_la_recette_code_leve_est_conclu_en_echec(mcps):
    b = _FauxBackend({"receipt": {"ok": False, "calls": 2, "units": 0, "refused": 0,
                                  "stopped": None, "writes": {}, "done": False,
                                  "error": "Traceback…\nKeyError: 'mrr'"}})
    W._traiter(b, _job(), recette)
    _, _, ok, erreur, _, res = b.gestes[-1]
    assert ok is False and res["outcome"] == "failed"
    assert erreur.startswith("recipe_failed:") and "KeyError" in erreur
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "failed"


def test_le_motif_garde_la_fin_d_une_longue_trace():
    """La trace (jusqu'à 2000 caractères) dépasse la note (400) : l'exception est à la
    FIN, c'est elle que l'alerte doit montrer."""
    trace = "Traceback (most recent call last):\n" + "  File \"recipe.py\", line 9\n" * 80 \
        + "oto.ToolError: tool_not_in_job: stripe_catalog"
    motif = recette.motif_d_echec({"stopped": None, "error": trace})
    assert len(motif) <= recette.conclusion._NOTE_MAX
    assert motif.startswith("recipe_failed: …") and motif.endswith("stripe_catalog")
    court = recette.motif_d_echec({"stopped": "invalid_input", "error": "unrecognized field"})
    assert court == "invalid_input: unrecognized field"


def test_le_motif_d_un_long_refus_garde_sa_tete():
    """Un refus d'une ligne (`tool_not_in_job`, `recipes/code.py`) nomme ses outils en
    TÊTE : couper par la fin les perdrait. Son code préfixe le motif."""
    refus = ("tool_not_in_job: this recipe calls ['stripe_catalog', 'stripe_event'], which "
             "agent 12 is not allowed to use (job 3). " + "Nothing was called. " * 40)
    motif = recette.motif_d_echec({"ok": False, "stopped": None, "code": "tool_not_in_job",
                                   "error": refus})
    assert len(motif) <= recette.conclusion._NOTE_MAX
    assert motif.startswith("tool_not_in_job: tool_not_in_job: this recipe calls ['stripe_catalog'")
    assert motif.endswith("…")


def test_un_recu_sans_ok_n_est_pas_un_echec():
    """Le reçu d'une recette DÉCLARATIVE n'a pas de clé `ok` : son absence ne dit rien."""
    assert recette.issue_du_recu({"stopped": None, "rows_built": 3, "done": True}) == "done"
    assert recette.issue_du_recu({"ok": True, "stopped": None, "calls": 4}) == "done"
    assert recette.issue_du_recu({"ok": True, "stopped": "max_calls"}) == "partial"
    # Une borne ET une trace (le code n'a pas rattrapé le refus de budget) : échec, inchangé.
    assert recette.issue_du_recu({"ok": False, "stopped": "max_calls",
                                  "error": "ToolError: budget_exhausted"}) == "failed"
    # Trop gros MAIS arrêté sur une borne : l'erreur l'emporte, comme avant.
    assert recette.issue_du_recu({"ok": False, "stopped": "max_writes",
                                  "error": "receipt_too_large: …"}) == "failed"


# ── Le report : refusé AVANT de démarrer, le travail retourne à la file ──────

class _FauxBackendAvecReport(_FauxBackend):
    def defer(self, job_id, retry_after, reason):
        self.gestes.append(("defer", job_id, retry_after, reason))
        return {"ok": True, "status": "pending", "reports": 1}


@pytest.mark.parametrize("statut,code", [(429, "sandbox_busy"), (429, "rate_limited"),
                                         (503, "route_busy")])
def test_un_refus_avant_demarrage_reporte_le_travail(mcps, statut, code):
    """Le bac à sable plein (ou la route lourde) : rien n'a tourné. Le travail est
    reporté avec le Retry-After du serveur, le run clos `blocked`, jamais conclu."""
    b = _FauxBackendAvecReport(refus=BackendError(f"/api/me/recipes → {statut} : plein",
                                                  status=statut, code=code, retry_after=42))
    W._traiter(b, _job(), recette)
    assert b.noms() == ["extend", "bind_run", "run_recipe", "defer"]
    _, job_id, attente, raison = b.gestes[-1]
    assert job_id == 11 and attente == 42 and raison.startswith(code)
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "blocked" and fin["note"].startswith(f"deferred: {code}")


def test_un_refus_sans_retry_after_reporte_avec_l_attente_par_defaut(mcps):
    b = _FauxBackendAvecReport(refus=BackendError("plein", status=429, code="sandbox_busy"))
    W._traiter(b, _job(), recette)
    assert b.gestes[-1][2] == recette.ATTENTE_PAR_DEFAUT_S


def test_un_autre_refus_reste_un_echec(mcps):
    b = _FauxBackendAvecReport(refus=BackendError("x", status=409, code="recipe_not_published"))
    with pytest.raises(recette.RecetteRefusee):
        W._traiter(b, _job(), recette)
    assert "defer" not in b.noms()


def test_un_bac_a_sable_injoignable_reporte_le_travail(mcps):
    """503 `sandbox_unavailable` : la box de recettes coupée, refusée AVANT le départ —
    rien n'a tourné. Reporté (jamais un échec sur l'unique tentative), run clos
    `blocked`, attente par défaut au premier report."""
    b = _FauxBackendAvecReport(refus=BackendError("/api/me/recipes → 503 : injoignable",
                                                  status=503, code="sandbox_unavailable"))
    W._traiter(b, _job(), recette)
    assert b.noms() == ["extend", "bind_run", "run_recipe", "defer"]
    _, job_id, attente, raison = b.gestes[-1]
    assert job_id == 11 and attente == recette.ATTENTE_PAR_DEFAUT_S
    assert raison.startswith("sandbox_unavailable")
    assert "complete" not in b.noms()
    fin = [a for a in mcps[0].appels if a[0] == "run_finish"][0][1]
    assert fin["outcome"] == "blocked" and fin["note"].startswith("deferred: sandbox_unavailable")


@pytest.mark.parametrize("reports,attente", [(None, 30), (0, 30), (1, 60), (2, 120),
                                             (3, 240), (4, 300), (29, 300), ("x", 30)])
def test_le_recul_grandit_avec_les_reports(mcps, reports, attente):
    job = _job()
    if reports is not None:
        job["payload"]["_reports"] = reports
    b = _FauxBackendAvecReport(refus=BackendError("x", status=503, code="sandbox_unavailable"))
    W._traiter(b, job, recette)
    assert b.gestes[-1][0] == "defer" and b.gestes[-1][2] == attente


def test_un_retry_after_du_serveur_prime_sur_le_recul(mcps):
    job = _job()
    job["payload"]["_reports"] = 5
    b = _FauxBackendAvecReport(refus=BackendError("x", status=503, code="sandbox_unavailable",
                                                  retry_after=12))
    W._traiter(b, job, recette)
    assert b.gestes[-1][2] == 12


@pytest.mark.parametrize("statut,code", [(503, None), (502, "sandbox_failed"),
                                         (504, "recipe_timeout"), (None, None),
                                         (400, "sandbox_unavailable"),
                                         (503, "sandbox_unavailable_x")])
def test_ce_qui_a_pu_demarrer_n_est_jamais_reporte(mcps, statut, code):
    """Un 503 sans code nommé (un proxy), un 502 (le processus est mort), un 504 (le
    serveur a cessé d'attendre), une panne de transport, un code d'outil dans un 400 :
    la recette a pu tourner — échec nommé, jamais un report."""
    b = _FauxBackendAvecReport(refus=BackendError("x", status=statut, code=code))
    with pytest.raises(recette.RecetteRefusee):
        W._traiter(b, _job(), recette)
    assert "defer" not in b.noms()


def test_un_travail_reporte_puis_re_reserve_avec_un_run_n_est_pas_rejoue(mcps):
    """La garde « jamais rejouée » tient toujours : un run lié = refus, sans appel."""
    b = _FauxBackendAvecReport(refus=BackendError("x", status=503, code="sandbox_unavailable"))
    with pytest.raises(recette.RecetteNonRejouee):
        W._traiter(b, _job(run_id="run-1"), recette)
    assert "run_recipe" not in b.noms() and "defer" not in b.noms()


def test_sans_verbe_de_report_le_refus_reste_un_echec(mcps):
    """Une file qui ne sait pas reporter (mode direct) : l'échec nommé, comme avant."""
    b = _FauxBackend(refus=BackendError("plein", status=429, code="sandbox_busy"))
    with pytest.raises(recette.RecetteRefusee):
        W._traiter(b, _job(), recette)


def test_le_retry_after_est_lu_dans_le_corps_ou_l_en_tete(monkeypatch):
    class _R:
        def __init__(self, corps, entetes):
            self.status_code, self._c, self.headers, self.text = 429, corps, entetes, ""
            self.content = b"x"

        def json(self):
            return self._c

    b = Backend(base="http://x", token="t")
    for corps, entetes, attendu in [
            ({"error": "sandbox_busy", "details": {"retry_after_seconds": 17}}, {}, 17),
            ({"error": "route_busy"}, {"Retry-After": "2"}, 2),
            ({"error": "rate_limited"}, {}, None)]:
        monkeypatch.setattr(b, "_reseau", lambda *a, _r=_R(corps, entetes), **k: _r)
        with pytest.raises(BackendError) as e:
            b.run_recipe({"op": "run"}, token="t", org=1)
        assert e.value.retry_after == attendu and e.value.code == corps["error"]
