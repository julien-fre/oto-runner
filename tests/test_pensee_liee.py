"""Les blocs de pensée d'un fil repris, depuis que leur signature porte ce qui les précède.

Sur Opus 5.6 et Sonnet 5.6, rejouer un bloc de pensée après une modification du `system`,
des `tools` ou d'un message antérieur est un 400. Ce que ces bancs tiennent :
- un fil tronqué part sans aucun bloc de pensée, sans message vidé, sans `tool_result`
  orphelin, et s'ouvre par un message user ;
- `drop_block` et son en-tête partent aux modèles qui les acceptent, à eux seuls ;
- un bloc de pensée au texte vide se rejoue tel que reçu ;
- la voie Chat Completions garde la coupe d'avant.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from oto_runner import agent_llm as A
from oto_runner import agent_llm_openai, agent_runtime
from oto_runner.agent_runtime import MAX_HISTORY_MESSAGES, AgentSpec
from tests.test_fins_et_arguments import _Outils

PENSEE = {"type": "thinking", "thinking": "", "signature": "sig"}
CAVIARDEE = {"type": "redacted_thinking", "data": "zz"}


def _tour(i):
    return [{"role": "assistant", "content": [PENSEE, CAVIARDEE, {
                "type": "tool_use", "id": f"t{i}", "name": "data_rows", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok"}]}]


def _fil(tours, ouverture="la consigne"):
    return [A.user_message(ouverture), *(m for i in range(tours) for m in _tour(i))]


def _types(messages):
    return [b["type"] for m in messages if isinstance(m["content"], list) for b in m["content"]]


def _valide(messages):
    """Ce que l'API exige : ouverture user, aucun message vide, chaque résultat derrière son appel."""
    assert messages[0]["role"] == "user"
    ouverts: set = set()
    for m in messages:
        assert m["content"], "un message vide est refusé"
        blocs = m["content"] if isinstance(m["content"], list) else []
        rendus = {b["tool_use_id"] for b in blocs if b["type"] == "tool_result"}
        assert rendus == ouverts
        ouverts = {b["id"] for b in blocs if b["type"] == "tool_use"}


@pytest.mark.parametrize("decalage", [0, 1], ids=["coupe-sur-un-appel", "coupe-sur-un-resultat"])
def test_un_fil_tronque_part_sans_pensee_et_reste_valide(decalage):
    fil = _fil(50)
    if decalage:
        fil.append(A.user_message("continue"))
    avant = copy.deepcopy(fil)
    rendu = agent_runtime._trim(fil, A)
    assert not {"thinking", "redacted_thinking"} & set(_types(rendu))
    assert rendu[0] == A.user_message("la consigne")
    assert len(rendu) <= MAX_HISTORY_MESSAGES + 1
    _valide(rendu)
    assert fil == avant, "le fil rechargé n'est pas muté"


def test_une_coupe_sur_un_message_user_n_ajoute_rien():
    suite = [m for i in range(29) for m in _tour(100 + i)]
    fil = [*_fil(10), A.user_message("reprends"), *suite, A.user_message("et encore")]
    rendu = agent_runtime._trim(fil, A)
    assert len(suite) + 2 == MAX_HISTORY_MESSAGES
    assert rendu[0] == A.user_message("reprends") and len(rendu) == MAX_HISTORY_MESSAGES
    _valide(rendu)


def test_un_tour_tout_en_pensee_ne_laisse_pas_de_message_vide():
    fil = [*_fil(40), {"role": "assistant", "content": [PENSEE]}, A.user_message("alors ?")]
    rendu = agent_runtime._trim(fil, A)
    _valide(rendu)
    assert rendu[-1] == A.user_message("alors ?")


def test_un_fil_court_garde_ses_blocs_de_pensee():
    fil = _fil(3)
    assert agent_runtime._trim(fil, A) == fil


def test_la_voie_chat_completions_garde_la_coupe_d_avant():
    fil = [{"role": "user", "content": str(i)} for i in range(80)]
    assert not hasattr(agent_llm_openai, "fil_tronque")
    assert agent_runtime._trim(fil, agent_llm_openai) == fil[-MAX_HISTORY_MESSAGES:]


@pytest.mark.parametrize("nom,attendu", [
    ("claude-opus-5-6", True), ("claude-sonnet-5-6", True), ("claude-haiku-5-5", True),
    ("claude-opus-5-5", True), ("claude-sonnet-5-5", True), ("claude-fable-5-1", True),
    ("claude-sonnet-5-6-20261201", True), ("claude-opus-6", True),
    ("claude-haiku-4-5", False), ("claude-haiku-4-5-20251001", False),
    ("claude-sonnet-4-20250514", False), ("claude-opus-4-8", False),
    ("claude-sonnet-5", False), ("claude-opus-5", False), ("claude-fable-5", False),
    ("claude-sonnet-5-20260601", False), ("claude-3-5-sonnet-20241022", False),
    ("mistral-medium-2604", False), ("", False)])
def test_quels_modeles_recoivent_le_reglage(nom, attendu):
    assert A.pensee_liee(nom) is attendu


class _Sdk:
    def __init__(self, transformations=None):
        self.messages, self.vu, self.transformations = self, [], transformations

    def Anthropic(self, api_key=None):  # noqa: N802 — le nom du SDK
        return self

    def create(self, **kwargs):
        self.vu.append(kwargs)
        return SimpleNamespace(stop_reason="end_turn", model=kwargs["model"],
                               content=[SimpleNamespace(type="text", text="fini")],
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                               input_transformations=self.transformations)


def _appeler(monkeypatch, sdk, **kw):
    monkeypatch.setattr(A, "_sdk", lambda: sdk)
    return A.complete(system="s", messages=[A.user_message("go")], tools=[], api_key="k", **kw)


def test_le_reglage_part_avec_son_en_tete(monkeypatch):
    monkeypatch.delenv("OTO_RUNNER_MODEL", raising=False)
    sdk = _Sdk()
    _appeler(monkeypatch, sdk)
    (vu,) = sdk.vu
    assert vu["model"] == "claude-sonnet-5-6", "le défaut du worker"
    assert vu["thinking"] == {"type": "adaptive",
                              "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    assert vu["extra_headers"] == {"anthropic-beta": "thinking-binding-controls-2026-08-01"}


def test_un_ancien_modele_ne_recoit_ni_l_un_ni_l_autre(monkeypatch):
    sdk = _Sdk()
    _appeler(monkeypatch, sdk, modele="claude-haiku-4-5", effort="none")
    assert not {"thinking", "extra_headers", "output_config"} & set(sdk.vu[0])


def test_les_blocs_ecartes_se_lisent_au_journal(monkeypatch):
    ecart = {"type": "thinking_dropped", "path": "messages.1.content.0",
             "reason": "prefix_binding_mismatch"}
    vus = []
    _appeler(monkeypatch, _Sdk([ecart]), on_event=lambda ev, c: vus.append((ev, c)))
    assert vus == [("pensee_ecartee", {"blocs": [ecart]})]
    _appeler(monkeypatch, _Sdk([]), on_event=lambda ev, c: vus.append((ev, c)))
    assert len(vus) == 1, "rien d'écarté, rien au journal"


def test_une_reprise_longue_part_sans_pensee_jusqu_au_fournisseur(monkeypatch):
    sdk = _Sdk()
    monkeypatch.setattr(A, "_sdk", lambda: sdk)
    agent_runtime.run(AgentSpec(system="s", tools=frozenset({"data_rows"})), _Outils(), A,
                      prompt="continue", history=_fil(50), api_key="k")
    envoye = sdk.vu[0]["messages"]
    assert "thinking" not in _types(envoye)
    assert envoye[0] == A.user_message("la consigne")


def test_un_bloc_de_pensee_se_rejoue_tel_que_recu():
    """Un texte vide n'est pas une absence, et un `null` DANS un appel est une valeur."""
    appel = {"type": "tool_use", "id": "t", "name": "n", "input": {"a": None}}
    for bloc in (PENSEE, CAVIARDEE, appel):
        assert A._block_to_dict(bloc) == bloc


def test_le_sdk_transmet_le_reglage_et_rend_les_blocs_intacts(monkeypatch):
    """Avec le vrai SDK, transport doublé : `block_binding` n'est pas typé hors bêta."""
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")
    vu = []

    def servir(requete):
        vu.append((requete.headers, json.loads(requete.content)))
        return httpx.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "stop_reason": "end_turn", "stop_sequence": None,
            "content": [PENSEE, CAVIARDEE, {"type": "text", "text": "fini"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "input_transformations": [{"type": "thinking_dropped", "path": "messages.1.content.0",
                                       "reason": "prefix_binding_mismatch"}]})

    client = anthropic.Anthropic(
        api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(servir)))
    monkeypatch.setattr(A, "_sdk", lambda: SimpleNamespace(Anthropic=lambda **_: client))
    evenements = []
    turn = A.complete(system="s", messages=[A.user_message("go")], tools=[], api_key="k",
                      modele="claude-opus-5-6", on_event=lambda *e: evenements.append(e))
    entetes, corps = vu[0]
    assert "thinking-binding-controls-2026-08-01" in entetes["anthropic-beta"]
    assert corps["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert turn.raw_content[:2] == [PENSEE, CAVIARDEE]
    assert evenements[0][1]["blocs"][0]["reason"] == "prefix_binding_mismatch"
