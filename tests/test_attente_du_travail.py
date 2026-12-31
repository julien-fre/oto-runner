"""Entre deux réservations vides, le worker attend auprès du backend (`op=wait`) et ne
dort que si l'attente n'a pas été tenue — jamais une boucle serrée de réservations."""
from __future__ import annotations

import pytest
import requests

from oto_runner import backend as B
from oto_runner import worker
from oto_runner.backend import Backend, BackendError


@pytest.fixture
def horloge(monkeypatch):
    h = {"t": 1000.0, "dormi": []}
    monkeypatch.setattr(worker.time, "monotonic", lambda: h["t"])

    def dormir(s):
        h["dormi"].append(s)
        h["t"] += s
    monkeypatch.setattr(worker.time, "sleep", dormir)
    monkeypatch.setattr(worker, "_arret_demande", False)   # d'autres modules le laissent posé
    return h


class _Bk:
    def __init__(self, horloge, *reponses):
        self.h, self.reponses, self.appels = horloge, list(reponses), []

    def attendre(self, duree, **kw):
        self.appels.append({"duree": duree, **kw})
        prise, r = self.reponses.pop(0)
        self.h["t"] += duree if prise == "tout" else prise
        if isinstance(r, Exception):
            raise r
        return r


def _reveils(n, prise=0.0):
    return [(prise, {"woken": True, "next_cursor": f"c{i}"}) for i in range(n)]


def test_un_reveil_ne_dort_pas_et_rend_son_curseur(horloge):
    bk = _Bk(horloge, (0.3, {"woken": True, "next_cursor": "a"}),
             ("tout", {"woken": False, "next_cursor": "a"}))
    attente = worker._Attente("anthropic", True, [7])
    attente(bk)
    assert horloge["dormi"] == []          # réveillé : il réclame tout de suite
    attente.travail_pris()
    attente(bk)
    assert horloge["dormi"] == []          # le réveil a donné un travail : aucune pause
    assert [a["cursor"] for a in bk.appels] == [None, "a"]
    assert bk.appels[0]["depot"] == "anthropic" and bk.appels[0]["org_key_only"] is True
    assert bk.appels[0]["org_ids"] == [7]
    assert all(12 <= a["duree"] <= 18 for a in bk.appels)


@pytest.mark.parametrize("reponse", [
    {}, {"woken": True}, {"woken": True, "next_cursor": None},
    {"woken": False, "next_cursor": "a"},          # rendu aussitôt : rien n'a été tenu
])
def test_une_attente_non_tenue_DORT(horloge, reponse):
    worker._Attente()(_Bk(horloge, (0.0, reponse)))
    assert len(horloge["dormi"]) == 1


def test_un_reveil_qui_n_avance_pas_DORT(horloge):
    bk = _Bk(horloge, *[(0.0, {"woken": True, "next_cursor": "a"})] * 3)
    attente = worker._Attente()
    attente(bk)
    assert horloge["dormi"] == []
    attente(bk)
    assert len(horloge["dormi"]) == 2      # la pause du réveil vide, puis le repli
    attente(bk)
    assert len(horloge["dormi"]) == 3 and min(horloge["dormi"][1:]) >= 12


def test_des_reveils_vides_se_paient_d_une_pause_croissante_et_bornee(horloge, monkeypatch):
    monkeypatch.setattr(worker.random, "uniform", lambda a, b: (a + b) / 2)
    bk, attente = _Bk(horloge, *_reveils(2000)), worker._Attente()
    for _ in range(2000):
        attente(bk)
    # borné au rythme du sondage, même après des heures
    assert horloge["dormi"] == [2, 4, 8] + [worker._POLL_S] * 1996


def test_la_premiere_pause_est_tiree_entre_1_et_3_s(horloge):
    for _ in range(200):
        bk, attente = _Bk(horloge, *_reveils(2)), worker._Attente()
        attente(bk), attente(bk)
    assert len(horloge["dormi"]) == 200 and len(set(horloge["dormi"])) > 1
    assert all(1 <= s <= 3 for s in horloge["dormi"])


@pytest.mark.parametrize("calme", ["travail pris", "attente au terme"])
def test_la_pause_repart_de_zero(horloge, monkeypatch, calme):
    monkeypatch.setattr(worker.random, "uniform", lambda a, b: (a + b) / 2)
    attente = worker._Attente()
    bk = _Bk(horloge, *_reveils(4))
    for _ in range(4):
        attente(bk)
    assert horloge["dormi"] == [2, 4, 8]
    if calme == "travail pris":
        attente.travail_pris()
        attendu = [2]
    else:
        attente(_Bk(horloge, ("tout", {"woken": False, "next_cursor": "c3"})))
        attendu = [worker._POLL_S, 2]
    bk = _Bk(horloge, (0.0, {"woken": True, "next_cursor": "x"}),
             (0.0, {"woken": True, "next_cursor": "y"}))
    attente(bk), attente(bk)
    assert horloge["dormi"][3:] == attendu


def test_arrete_pendant_la_pause_il_n_attend_plus(horloge, monkeypatch):
    bk, attente = _Bk(horloge, *_reveils(1)), worker._Attente()
    attente(bk)
    monkeypatch.setattr(worker, "_arret_demande", True)
    attente(bk)
    assert len(bk.appels) == 1 and len(horloge["dormi"]) == 1


@pytest.mark.parametrize("recettes", [False, True])
def test_les_deux_boucles_disent_le_travail_pris(monkeypatch, recettes):
    """Réveillé, puis servi : l'attente suivante ne paie aucune pause."""
    from test_place_avant_le_travail import _Backend, _Ferme, _lancer
    monkeypatch.setattr(worker, "_arret_demande", False)
    pris, vus = [], []
    monkeypatch.setattr(worker._Attente, "travail_pris", lambda self: pris.append(1))

    class _Bk(_Backend):
        def claim(self, **kw):
            vus.append(1)
            if len(vus) == 1:
                return {"id": 1, "kind": "start", "attempts": 1}
            worker._demander_arret(15, None)
            return None
    if recettes:
        monkeypatch.setattr(worker, "_POLL_S", 0)
        monkeypatch.setattr(worker, "_un_travail", lambda *a: None)
        worker._boucle_des_recettes(_Bk([]))
    else:
        _lancer(monkeypatch, _Ferme(["a" * 32, "b" * 32]), _Bk([]))
    monkeypatch.setattr(worker, "_arret_demande", False)
    assert pris == [1]


def test_un_400_du_au_seul_curseur_se_reessaie_sans_lui(horloge):
    bk = _Bk(horloge, (0.0, {"woken": True, "next_cursor": "a"}),
             (0.0, BackendError("curseur", status=400, code="invalid_cursor")),
             ("tout", {"woken": False, "next_cursor": "b"}),
             ("tout", {"woken": False, "next_cursor": "b"}))
    attente = worker._Attente()
    attente(bk)
    attente.travail_pris()
    attente(bk), attente(bk)
    assert [a["cursor"] for a in bk.appels] == [None, "a", None, "b"]
    assert horloge["dormi"] == []          # l'attente n'a pas été coupée


def test_un_400_qui_survit_au_curseur_coupe_l_attente(horloge):
    bk = _Bk(horloge, (0.0, {"woken": True, "next_cursor": "a"}),
             (0.0, BackendError("non", status=400)), (0.0, BackendError("non", status=400)))
    attente = worker._Attente()
    attente(bk)
    attente.travail_pris()
    for _ in range(3):
        attente(bk)
    assert len(bk.appels) == 3 and len(horloge["dormi"]) == 3


@pytest.mark.parametrize("corps", [b"<html>maintenance</html>", b"[]", b"null"])
def test_un_200_illisible_est_une_panne_pas_un_arret(horloge, monkeypatch, corps):
    def poster(url, **kw):
        r = requests.Response()
        r.status_code, r._content = 200, corps
        return r
    monkeypatch.setattr(B, "post_with_deadline", poster)
    bk = Backend(base="http://x", token="t")
    for appel in (bk.claim, lambda: bk.attendre(15)):
        with pytest.raises(BackendError, match="illisible") as e:
            appel()
        assert e.value.status is None      # rejouable, comme une réponse perdue
    worker._Attente()(bk)
    assert len(horloge["dormi"]) == 1


@pytest.mark.parametrize("statut", [400, 403])
def test_un_backend_qui_ne_sert_pas_l_attente_n_est_redemande_que_plus_tard(horloge, statut):
    bk = _Bk(horloge, (0.0, BackendError("non", status=statut)),
             ("tout", {"woken": False, "next_cursor": "a"}))
    attente = worker._Attente()
    for _ in range(5):
        attente(bk)
    assert len(bk.appels) == 1 and len(horloge["dormi"]) == 5
    horloge["t"] += worker._SANS_ATTENTE_S
    attente(bk)
    assert len(bk.appels) == 2 and len(horloge["dormi"]) == 5


@pytest.mark.parametrize("statut", [None, 429, 500, 502])
def test_une_panne_passagere_dort_puis_retente(horloge, statut):
    bk = _Bk(horloge, (0.0, BackendError("panne", status=statut)),
             ("tout", {"woken": False, "next_cursor": "a"}))
    attente = worker._Attente()
    attente(bk), attente(bk)
    assert len(bk.appels) == 2 and len(horloge["dormi"]) == 1


def test_aucune_place_n_est_tenue_pendant_l_attente(monkeypatch):
    """Sur la vraie boucle : la place prise pour réclamer est rendue avant d'attendre."""
    from test_place_avant_le_travail import _Backend, _Ferme, _lancer
    monkeypatch.setattr(worker, "_arret_demande", False)
    prov = _Ferme(["a" * 32, "b" * 32])
    vues = []

    class _Bk(_Backend):
        def claim(self, **kw):
            self.claims += 1
            return None

        def attendre(self, duree, **kw):
            vues.append((prov.tenue, list(prov.rendues)))
            if self.claims == 2:
                worker._demander_arret(15, None)
            return {"woken": True, "next_cursor": str(self.claims)}
    bk = _Bk([])
    _lancer(monkeypatch, prov, bk)
    assert bk.claims == 2, "réveillé, il réclame ; arrêté pendant l'attente, il ne prend rien"
    assert vues == [(None, ["a" * 32]), (None, ["a" * 32, "b" * 32])]
