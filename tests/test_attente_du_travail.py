"""Entre deux réservations vides, le worker attend auprès du backend (`op=wait`) et ne
dort que si l'attente n'a pas été tenue — jamais une boucle serrée de réservations."""
from __future__ import annotations

import pytest

from oto_runner import worker
from oto_runner.backend import BackendError


@pytest.fixture
def horloge(monkeypatch):
    h = {"t": 1000.0, "dormi": []}
    monkeypatch.setattr(worker.time, "monotonic", lambda: h["t"])

    def dormir(s):
        h["dormi"].append(s)
        h["t"] += s
    monkeypatch.setattr(worker.time, "sleep", dormir)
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


def test_un_reveil_ne_dort_pas_et_rend_son_curseur(horloge):
    bk = _Bk(horloge, (0.3, {"woken": True, "next_cursor": "a"}),
             ("tout", {"woken": False, "next_cursor": "a"}))
    attente = worker._Attente("anthropic", True, [7])
    attente(bk), attente(bk)
    assert horloge["dormi"] == []
    assert [a["cursor"] for a in bk.appels] == [None, "a"]
    assert bk.appels[0]["depot"] == "anthropic" and bk.appels[0]["org_key_only"] is True
    assert bk.appels[0]["org_ids"] == [7]
    assert all(16 <= a["duree"] <= 24 for a in bk.appels)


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
    for _ in range(3):
        attente(bk)
    assert len(horloge["dormi"]) == 2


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
    from tests.test_place_avant_le_travail import _Backend, _Ferme, _lancer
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
