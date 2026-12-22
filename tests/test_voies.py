"""Le worker à VOIES (`OTO_RUNNER_LANES`) : plusieurs familles dans un processus, selon la
demande — sans rien changer au worker d'une seule famille.

Ce que ces bancs tiennent :
- sans `OTO_RUNNER_LANES`, `worker.main` est le worker d'avant (aucune voie montée) ;
- chaque voie a SON secret et SES réglages : rien d'une voie n'est visible depuis une autre ;
- la rotation est équitable : une famille qui a toujours du travail ne prive pas l'autre ;
- une voie sandbox ne réserve jamais sans place de la box ;
- le plafond d'une voie vaut pour tous les processus du pool ;
- une voie en panne n'arrête pas les autres.
"""
import fcntl
import os

import pytest

import oto_runner.worker as worker
from oto_runner import voies
from oto_runner.backend import BackendError


@pytest.fixture(autouse=True)
def _propre(monkeypatch, tmp_path):
    worker._arret_demande = False
    monkeypatch.setattr(worker, "_POLL_S", 0)
    monkeypatch.setattr(voies.time, "sleep", lambda _s: None)
    monkeypatch.setenv("OTO_RUNNER_ARMED", "1")
    monkeypatch.setenv(voies.ENV_DOSSIER, str(tmp_path / "pool"))
    for k in list(os.environ):
        if k.startswith(voies.PREFIXE) or k in voies.PAR_VOIE or k == voies.ENV_VOIES:
            monkeypatch.delenv(k, raising=False)
    yield
    worker._arret_demande = False


class _Provider:
    """Un provider de boucle : lit son modèle dans l'environnement À L'APPEL, comme les vrais."""
    ONE_SHOT = False
    __name__ = "agent_banc"

    @staticmethod
    def depot():
        return os.environ.get("BANC_DEPOT", "anthropic")

    @staticmethod
    def resolve_key():
        return "x"

    @staticmethod
    def model():
        return os.environ.get("OTO_RUNNER_MODEL") or "defaut"


class _Sandbox(_Provider):
    """Une voie de la box : place avant le claim."""
    ONE_SHOT = True
    RESERVE_SA_PLACE = True
    ENGINE = "farm"
    __name__ = "agent_ferme"

    class PlacesNonServies(RuntimeError):
        pass

    places = []          # ce que la ferme rendra, dans l'ordre (None = pleine)
    gestes = []

    @classmethod
    def reserver_place(cls, attente_s=20):
        cls.gestes.append(("reserver", attente_s))
        return cls.places.pop(0) if cls.places else None

    @classmethod
    def tenir_place(cls, jeton):
        cls.gestes.append(("tenir", jeton))

    @classmethod
    def lacher_place(cls):
        cls.gestes.append(("lacher",))


class _Backend:
    """La file d'UNE famille : rend ses travaux, note chaque claim."""

    def __init__(self, nom, jobs=0, panne=None):
        self.nom, self.jobs, self.panne = nom, jobs, panne
        self.claims = []
        self.base = "https://exemple.invalide"

    def claim(self, **kw):
        self.claims.append(kw)
        if self.panne:
            raise self.panne
        if self.jobs == 0:
            return None
        if self.jobs > 0:
            self.jobs -= 1
        return {"id": f"{self.nom}-{len(self.claims)}", "kind": "start", "attempts": 1}


def _armer(monkeypatch, backends, providers=None, budget=8):
    """Backends rendus par secret, providers par OTO_RUNNER_PROVIDER ; la boucle s'arrête
    après `budget` travaux. → la liste des travaux joués, avec ce que chacun a vu."""
    providers = providers or {}
    monkeypatch.setattr(worker, "Backend", lambda token: backends[token])
    monkeypatch.setattr(worker, "get_provider",
                        lambda: providers.get(os.environ.get("OTO_RUNNER_PROVIDER"), _Provider))
    joues = []

    def _un_travail(backend, job, provider, file=None):
        joues.append({"job": job["id"], "backend": backend.nom,
                      "secret": os.environ.get("OTO_WORKER_SECRET"),
                      "modele": provider.model(),
                      "cles_seules": worker._cles_clients_seules(),
                      "env_b": os.environ.get("OTO_RUNNER_OPENAI_BASE")})
        if len(joues) >= budget:
            worker._demander_arret(15, None)

    monkeypatch.setattr(worker, "_un_travail", _un_travail)
    return joues


def _voie(monkeypatch, nom, secret, **env):
    monkeypatch.setenv(f"{voies.PREFIXE}{nom.upper()}_OTO_WORKER_SECRET", secret)
    for k, v in env.items():
        monkeypatch.setenv(f"{voies.PREFIXE}{nom.upper()}_{k}", v)


def _arret_apres(n_tours):
    """Arrête la boucle après n tours à vide (le sommeil est neutralisé)."""
    compte = {"n": 0}

    def dormir(_s):
        compte["n"] += 1
        if compte["n"] >= n_tours:
            worker._demander_arret(15, None)
    return dormir


# ── la liste des voies ───────────────────────────────────────────────────────

def test_la_liste_des_voies_et_leurs_plafonds():
    assert voies.lire_voies("anthropic:2, openrouter ,farm:1") == [
        ("anthropic", 2), ("openrouter", None), ("farm", 1)]


@pytest.mark.parametrize("brut", ["", " , ", "anthropic,anthropic", "open-router",
                                  "open_router", "anthropic:0", "anthropic:x"])
def test_une_liste_illisible_arrete_le_pool(brut):
    with pytest.raises(SystemExit):
        voies.lire_voies(brut)


# ── le mode d'avant ──────────────────────────────────────────────────────────

def test_sans_voies_le_worker_est_celui_d_avant(monkeypatch):
    """`OTO_RUNNER_LANES` absent : aucune voie n'est montée, le claim part avec les
    mots-clés d'avant, sous le secret d'avant."""
    monkeypatch.setattr(voies, "boucle", lambda: pytest.fail("le pool ne doit pas tourner"))
    monkeypatch.setenv("OTO_WORKER_SECRET", "otow_seul")
    monkeypatch.setenv("OTO_RUNNER_ORG_KEYS_ONLY", "1")
    monkeypatch.setenv("OTO_RUNNER_METERS_USAGE", "1")
    secrets, b = [], _Backend("seul")

    def fabrique(token):
        secrets.append(token)
        return b
    monkeypatch.setattr(worker, "Backend", fabrique)
    monkeypatch.setattr(worker, "get_provider", lambda: _Provider)
    monkeypatch.setattr(worker.time, "sleep", _arret_apres(1))
    worker.main()
    assert secrets == ["otow_seul"]
    assert b.claims == [{"lease_seconds": 600, "depot": "anthropic", "org_key_only": True,
                         "meters_usage": True}]


def test_une_voie_reserve_exactement_comme_le_worker_seul(monkeypatch):
    """Mêmes réglages posés dans une voie → mêmes mots-clés de claim qu'un worker seul."""
    reglages = {"OTO_RUNNER_ORG_KEYS_ONLY": "1", "OTO_RUNNER_METERS_USAGE": "1",
                "OTO_RUNNER_ORGS": "12,34"}
    seul = _Backend("seul")
    monkeypatch.setattr(worker, "Backend", lambda token: seul)
    monkeypatch.setattr(worker, "get_provider", lambda: _Provider)
    monkeypatch.setattr(worker.time, "sleep", _arret_apres(1))
    for k, v in reglages.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("OTO_WORKER_SECRET", "otow_seul")
    worker.main()
    worker._arret_demande = False
    for k in [*reglages, "OTO_WORKER_SECRET"]:
        monkeypatch.delenv(k)

    pool = _Backend("pool")
    _armer(monkeypatch, {"otow_a": pool})
    _voie(monkeypatch, "anthropic", "otow_a", **reglages)
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic")
    monkeypatch.setattr(voies.time, "sleep", _arret_apres(1))
    worker.main()
    assert pool.claims == seul.claims


# ── secret et réglages par voie ──────────────────────────────────────────────

def test_chaque_voie_a_son_secret_et_ses_reglages(monkeypatch):
    a, o = _Backend("anthropic", jobs=-1), _Backend("openrouter", jobs=-1)
    joues = _armer(monkeypatch, {"otow_a": a, "otow_o": o}, budget=4)
    _voie(monkeypatch, "anthropic", "otow_a", OTO_RUNNER_ORG_KEYS_ONLY="1",
          OTO_RUNNER_MODEL="claude-x")
    _voie(monkeypatch, "openrouter", "otow_o", OTO_RUNNER_MODEL="deepseek-y",
          OTO_RUNNER_OPENAI_BASE="https://or.invalide", BANC_DEPOT="openrouter")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic,openrouter")
    monkeypatch.setenv("OTO_RUNNER_MODEL_TEMOIN", "intact")
    worker.main()
    par = {j["backend"]: j for j in joues}
    assert par["anthropic"] == {**par["anthropic"], "secret": "otow_a", "modele": "claude-x",
                                "cles_seules": True, "env_b": None}
    assert par["openrouter"] == {**par["openrouter"], "secret": "otow_o",
                                 "modele": "deepseek-y", "cles_seules": False,
                                 "env_b": "https://or.invalide"}
    assert a.claims[0]["depot"] == "anthropic" and a.claims[0]["org_key_only"] is True
    assert o.claims[0]["depot"] == "openrouter" and "org_key_only" not in o.claims[0]
    # Rien d'une voie ne reste dans l'environnement du processus.
    assert "OTO_WORKER_SECRET" not in os.environ and "OTO_RUNNER_MODEL" not in os.environ
    assert os.environ["OTO_RUNNER_MODEL_TEMOIN"] == "intact"


def test_un_reglage_de_famille_pose_pour_tout_le_processus_est_refuse(monkeypatch):
    _voie(monkeypatch, "anthropic", "otow_a")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic")
    monkeypatch.setenv("OTO_WORKER_SECRET", "otow_global")
    with pytest.raises(SystemExit, match="OTO_WORKER_SECRET"):
        worker.main()


def test_une_voie_sans_son_secret_ne_demarre_pas_et_les_autres_si(monkeypatch):
    o = _Backend("openrouter", jobs=-1)
    joues = _armer(monkeypatch, {"otow_o": o}, budget=2)
    monkeypatch.setenv(f"{voies.PREFIXE}ANTHROPIC_OTO_RUNNER_MODEL", "claude-x")
    _voie(monkeypatch, "openrouter", "otow_o")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic,openrouter")
    worker.main()
    assert [j["backend"] for j in joues] == ["openrouter", "openrouter"]


def test_aucune_voie_montee_arrete_le_pool(monkeypatch):
    _armer(monkeypatch, {})
    monkeypatch.setenv(f"{voies.PREFIXE}ANTHROPIC_OTO_RUNNER_MODEL", "claude-x")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic")
    with pytest.raises(SystemExit, match="aucune voie"):
        worker.main()


# ── rotation et équité ───────────────────────────────────────────────────────

def test_deux_familles_toujours_pleines_alternent(monkeypatch):
    a, o = _Backend("anthropic", jobs=-1), _Backend("openrouter", jobs=-1)
    joues = _armer(monkeypatch, {"otow_a": a, "otow_o": o}, budget=6)
    _voie(monkeypatch, "anthropic", "otow_a")
    _voie(monkeypatch, "openrouter", "otow_o", BANC_DEPOT="openrouter")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic,openrouter")
    worker.main()
    assert [j["backend"] for j in joues] == ["anthropic", "openrouter"] * 3


def test_la_voie_qui_a_du_travail_le_prend_sans_attendre(monkeypatch):
    """La file vide d'une famille ne coûte qu'un claim : l'autre est servie aussitôt."""
    a, o = _Backend("anthropic", jobs=0), _Backend("openrouter", jobs=3)
    joues = _armer(monkeypatch, {"otow_a": a, "otow_o": o}, budget=3)
    _voie(monkeypatch, "anthropic", "otow_a")
    _voie(monkeypatch, "openrouter", "otow_o", BANC_DEPOT="openrouter")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic,openrouter")
    dodos = []
    monkeypatch.setattr(voies.time, "sleep", dodos.append)
    worker.main()
    assert [j["backend"] for j in joues] == ["openrouter"] * 3
    assert dodos == []          # jamais de respiration tant qu'une voie a du travail
    assert len(a.claims) == 3   # mais la voie vide garde son tour (et sa présence)


def test_un_tour_sans_travail_respire_une_fois(monkeypatch):
    a, o = _Backend("anthropic"), _Backend("openrouter")
    _armer(monkeypatch, {"otow_a": a, "otow_o": o})
    _voie(monkeypatch, "anthropic", "otow_a")
    _voie(monkeypatch, "openrouter", "otow_o", BANC_DEPOT="openrouter")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic,openrouter")
    monkeypatch.setattr(voies.time, "sleep", _arret_apres(2))
    worker.main()
    assert len(a.claims) == len(o.claims) == 2


# ── la place de la box ───────────────────────────────────────────────────────

def _sandbox(monkeypatch, places):
    _Sandbox.places, _Sandbox.gestes = list(places), []
    _voie(monkeypatch, "farm", "otow_f", OTO_RUNNER_PROVIDER="claude-farm",
          OTO_RUNNER_ORG_KEYS_ONLY="1")


def test_une_voie_sandbox_ne_reserve_jamais_sans_place(monkeypatch):
    f = _Backend("farm", jobs=-1)
    _armer(monkeypatch, {"otow_f": f}, providers={"claude-farm": _Sandbox})
    _sandbox(monkeypatch, places=[None, None])
    monkeypatch.setenv(voies.ENV_VOIES, "farm")
    monkeypatch.setattr(voies.time, "sleep", _arret_apres(2))
    worker.main()
    assert f.claims == []
    assert [g[0] for g in _Sandbox.gestes] == ["reserver", "reserver"]
    # Attente courte : une box pleine ne bloque pas les autres voies.
    assert _Sandbox.gestes[0][1] == voies.ATTENTE_PLACE_DEFAUT_S


def test_place_tenue_avant_le_claim_et_rendue_apres(monkeypatch):
    f = _Backend("farm", jobs=1)
    joues = _armer(monkeypatch, {"otow_f": f}, providers={"claude-farm": _Sandbox})
    _sandbox(monkeypatch, places=["p1", "p2"])
    monkeypatch.setenv(voies.ENV_VOIES, "farm")
    monkeypatch.setattr(voies.time, "sleep", _arret_apres(1))
    worker.main()
    assert [j["backend"] for j in joues] == ["farm"]
    assert _Sandbox.gestes == [("reserver", 2.0), ("tenir", "p1"), ("lacher",),
                               ("reserver", 2.0), ("tenir", "p2"), ("lacher",)]
    assert f.claims[0]["engine"] == "farm" and f.claims[0]["lease_seconds"] == 960


def test_une_box_pleine_laisse_passer_la_boucle(monkeypatch):
    f, a = _Backend("farm", jobs=-1), _Backend("anthropic", jobs=-1)
    joues = _armer(monkeypatch, {"otow_f": f, "otow_a": a},
                   providers={"claude-farm": _Sandbox}, budget=3)
    _sandbox(monkeypatch, places=[])
    _voie(monkeypatch, "anthropic", "otow_a")
    monkeypatch.setenv(voies.ENV_VOIES, "farm,anthropic")
    worker.main()
    assert [j["backend"] for j in joues] == ["anthropic"] * 3
    assert f.claims == []


def test_une_ferme_sans_file_des_places_met_la_voie_en_repit(monkeypatch):
    class _SansFile(_Sandbox):
        @classmethod
        def reserver_place(cls, attente_s=20):
            raise cls.PlacesNonServies("404")
    f, a = _Backend("farm", jobs=-1), _Backend("anthropic", jobs=-1)
    joues = _armer(monkeypatch, {"otow_f": f, "otow_a": a},
                   providers={"claude-farm": _SansFile}, budget=2)
    _sandbox(monkeypatch, places=[])
    _voie(monkeypatch, "anthropic", "otow_a")
    monkeypatch.setenv(voies.ENV_VOIES, "farm,anthropic")
    worker.main()
    assert f.claims == []       # jamais de claim sans place, même sur une ferme ancienne
    assert [j["backend"] for j in joues] == ["anthropic", "anthropic"]


# ── le plafond d'une voie ────────────────────────────────────────────────────

def test_le_plafond_vaut_pour_tous_les_processus_du_pool(monkeypatch, tmp_path):
    """Un autre processus tient le seul créneau d'anthropic : la voie ne réserve pas, et
    l'autre famille est servie."""
    a, o = _Backend("anthropic", jobs=-1), _Backend("openrouter", jobs=-1)
    joues = _armer(monkeypatch, {"otow_a": a, "otow_o": o}, budget=2)
    _voie(monkeypatch, "anthropic", "otow_a")
    _voie(monkeypatch, "openrouter", "otow_o", BANC_DEPOT="openrouter")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic:1,openrouter")
    dossier = tmp_path / "pool"
    dossier.mkdir()
    autre = os.open(str(dossier / "anthropic.0.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(autre, fcntl.LOCK_EX | fcntl.LOCK_NB)   # un pair tient le créneau
    try:
        worker.main()
    finally:
        os.close(autre)
    assert a.claims == []
    assert [j["backend"] for j in joues] == ["openrouter", "openrouter"]


def test_le_creneau_est_rendu_apres_le_travail(monkeypatch):
    v = voies.Voie(nom="anthropic", plafond=2, env={})
    os.makedirs(voies._dossier(), exist_ok=True)
    c1, c2 = voies.prendre_creneau(v), voies.prendre_creneau(v)
    assert c1 not in (None, False) and c2 not in (None, False)
    assert voies.prendre_creneau(v) is False        # plafond 2 atteint
    voies.rendre_creneau(c1)
    c3 = voies.prendre_creneau(v)
    assert c3 not in (None, False)
    voies.rendre_creneau(c2)
    voies.rendre_creneau(c3)
    assert voies.prendre_creneau(voies.Voie(nom="x", plafond=None, env={})) is None


# ── une voie en panne ────────────────────────────────────────────────────────

def test_une_voie_en_panne_n_arrete_pas_les_autres(monkeypatch):
    a = _Backend("anthropic", panne=BackendError("502 Bad Gateway"))
    o = _Backend("openrouter", jobs=-1)
    joues = _armer(monkeypatch, {"otow_a": a, "otow_o": o}, budget=3)
    _voie(monkeypatch, "anthropic", "otow_a")
    _voie(monkeypatch, "openrouter", "otow_o", BANC_DEPOT="openrouter")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic,openrouter")
    worker.main()
    assert [j["backend"] for j in joues] == ["openrouter"] * 3


def test_une_exception_inattendue_d_une_voie_n_arrete_pas_les_autres(monkeypatch):
    a = _Backend("anthropic", panne=ValueError("réponse illisible"))
    o = _Backend("openrouter", jobs=-1)
    joues = _armer(monkeypatch, {"otow_a": a, "otow_o": o}, budget=2)
    _voie(monkeypatch, "anthropic", "otow_a")
    _voie(monkeypatch, "openrouter", "otow_o", BANC_DEPOT="openrouter")
    monkeypatch.setenv(voies.ENV_VOIES, "anthropic,openrouter")
    worker.main()
    assert [j["backend"] for j in joues] == ["openrouter"] * 2


def test_le_repit_double_et_se_remet_a_zero(monkeypatch):
    monkeypatch.setattr(worker, "_POLL_S", 10)
    t = {"now": 1000.0}
    monkeypatch.setattr(voies.time, "monotonic", lambda: t["now"])
    b = _Backend("anthropic", panne=ValueError("réponse illisible"))
    v = voies.Voie(nom="anthropic", plafond=None, env={}, backend=b, provider=_Provider,
                   reglages={"depot": "anthropic"})
    assert voies.essayer(v) is False and v.repit_jusqu_a == 1010.0
    assert voies.essayer(v) is False and len(b.claims) == 1     # en répit : pas de claim
    t["now"] = 1011.0
    voies.essayer(v)
    assert v.repit_jusqu_a == 1031.0                            # 10 s, puis 20 s
    b.panne, t["now"] = None, 1032.0
    assert voies.essayer(v) is False and v.echecs == 0          # file vide : rétablie


def test_un_claim_refuse_se_redemande_au_rythme_d_un_worker_seul(monkeypatch):
    """Un backend qui redémarre refuse tous les claims : le pool ne doit pas rester muet
    5 min après son retour."""
    monkeypatch.setattr(worker, "_POLL_S", 10)
    t = {"now": 1000.0}
    monkeypatch.setattr(voies.time, "monotonic", lambda: t["now"])
    b = _Backend("anthropic", panne=BackendError("502"))
    v = voies.Voie(nom="anthropic", plafond=None, env={}, backend=b, provider=_Provider,
                   reglages={"depot": "anthropic"})
    for _ in range(5):
        voies.essayer(v)
        assert v.repit_jusqu_a == t["now"] + 10
        t["now"] += 11
