"""Le travail RECETTE : jouer une recette publiée d'une org, sans modèle.

Un déclencheur peut porter une recette au lieu d'une procédure et d'un modèle
(oto-backend, `runner_triggers.recipe`) : à l'horloge, au webhook ou à la demande,
le backend enfile un travail `start` dont la charge porte `recipe` et la famille
`recette`. Seul un worker qui réserve avec le dépôt `recette` le voit
(`OTO_RUNNER_DEPOT=recette`) : un worker de modèle ne le réserve jamais, sa famille
ne correspond à aucun dépôt de clé.

Le travail ne lance AUCUNE boucle agentique. Il :
1. refuse d'être REJOUÉ — une recette qui a commencé a pu écrire et envoyer ; la
   relancer depuis le début doublerait ses écritures (`recipe_job_not_replayed`) ;
2. prolonge son bail à la durée d'une recette (`BAIL_S`) ;
3. ouvre un run technique (`run_start`), le lie au travail (`bind_run`) ;
4. appelle `POST /api/me/recipes {op: "run"}` avec le jeton DÉLÉGUÉ, l'org du
   travail (`X-Oto-Org`) et le run (`X-Oto-Run`, oto#227) en en-têtes : la recette
   tourne côté serveur, sous l'identité de qui a posé le déclencheur, et ses appels
   se rangent sous ce run ;
5. lit le reçu : rien d'arrêté = `done`, un arrêt (borne, page max, reprise
   possible) = `partial` ; un refus HTTP = `failed`, son code nommé — sauf un refus
   AVANT le départ (bac à sable plein ou injoignable, route lourde au plafond) : le
   travail est alors REPORTÉ (`op=defer`), jamais conclu ;
6. clôt le run (`run_finish`, une ligne de comptes) et conclut le travail
   (`complete`, `result = {recipe_receipt, outcome}`).

⚠️ La recette s'exécute dans le BACKEND (le même moteur que `oto_recipe op=run`),
pas ici : ce worker n'est qu'un exécutant de file qui porte une identité.
"""
from __future__ import annotations

import os
import time
from typing import Optional

from . import conclusion
from .backend import BackendError

#: Le dépôt que déclare un worker de recettes à la réservation (contrat §3) : la
#: famille des travaux de recette, que seul ce worker voit.
DEPOT = "recette"
#: L'environnement qui met le worker en mode recettes.
ENV_DEPOT = "OTO_RUNNER_DEPOT"
#: L'échéance murale de l'appel d'une recette : une recette-code est bornée à 600 s
#: côté serveur (`code.MAX_SECONDES`), plus la grâce du pont. Le bail la DÉPASSE d'une
#: marge : l'appel est synchrone, rien ne prolonge le bail pendant qu'il tourne, et un
#: bail échu à la seconde où l'appel rend laisserait un autre worker re-réserver le
#: travail (et l'échouer en `recipe_job_not_replayed`) avant sa conclusion.
ECHEANCE_S = 900
BAIL_S = ECHEANCE_S + 120
#: Les arrêts qui ne sont PAS une borne : la recette est allée au bout.
_FINS_NATURELLES = (None, "", "end", "end_of_results", "done")


def mode_recette() -> bool:
    return (os.environ.get(ENV_DEPOT) or "").strip().lower() == DEPOT


# ── le « provider » d'un worker de recettes ─────────────────────────────────────
# Le worker passe un provider partout (journal, conclusion, boucle de réservation) :
# celui-ci ne sert aucun modèle et ne tient aucune clé. Il dit seulement qui il est.
def model() -> str:
    return DEPOT


def depot() -> str:
    return DEPOT


#: Les refus du serveur qui disent « rien n'a démarré, réessaie plus tard » : le bac à
#: sable plein (`functions/places.py`) et les bornes de la route lourde
#: (`api/routes_lourdes.py`). Le travail est alors REPORTÉ (`op=defer`), jamais conclu.
REFUS_AVANT_DEMARRAGE = frozenset({(429, "sandbox_busy"), (429, "rate_limited"),
                                   (503, "route_busy")})
#: L'attente quand le refus ne dit pas combien (le serveur la borne à 5–600 s).
ATTENTE_PAR_DEFAUT_S = 30
#: Le bac à sable DISTANT injoignable (503 `sandbox_unavailable` : la box de recettes
#: coupée, un certificat refusé, une autre version au-delà de la tolérance). La route ne
#: le rend qu'AVANT le départ du processus (`functions/pont.py` : l'ouverture ; après le
#: départ, une panne d'outil reste dans le reçu, une mort du processus est un 502) — rien
#: n'a tourné, reporter est sûr. Le refus ne dit pas combien attendre : recul exponentiel
#: sur les reports déjà faits (`payload._reports`), borné ; le serveur borne leur nombre
#: (au-delà, `recipe_never_started`).
INDISPONIBLE = (503, "sandbox_unavailable")
ATTENTE_INDISPONIBLE_MAX_S = 300


def attente_indisponible(reports) -> int:
    """30 s, 60 s, 120 s… puis `ATTENTE_INDISPONIBLE_MAX_S` : le recul d'un report sur
    un bac à sable distant injoignable, selon les reports déjà faits."""
    try:
        n = max(0, int(reports or 0))
    except (TypeError, ValueError):
        n = 0
    return min(ATTENTE_INDISPONIBLE_MAX_S, ATTENTE_PAR_DEFAUT_S * 2 ** min(n, 10))


#: La patience d'un RAPPORT refusé en 429 (limite de débit) une fois le travail fait :
#: `run_finish`, `complete`, `defer` se rejouent jusqu'à ce cumul d'attente, le bail
#: prolongé d'autant (`conclusion.avec_patience`). Une recette n'est jamais rejouée :
#: un reçu perdu, c'est un travail qui reste réservé jusqu'à l'expiration de son bail
#: puis qui meurt sur son unique tentative (22/12/2026, travail 137367).
PATIENCE_RAPPORT_S = 300


def attente_du_report(e, reports) -> int:
    """L'attente d'un report : le `Retry-After` du serveur s'il le dit, sinon le recul
    borné sur les reports déjà faits (`attente_indisponible` : 30 s → 300 s)."""
    dit = getattr(e, "retry_after", None)
    if dit is not None:
        return int(dit)
    return attente_indisponible(reports)


class RecetteNonRejouee(RuntimeError):
    """`recipe_job_not_replayed` : un travail de recette re-réservé n'est jamais rejoué."""


class RecetteRefusee(RuntimeError):
    """La route a refusé la recette (HTTP ≥ 400, ou transport) : son code nommé."""


class RecetteHorsMode(RuntimeError):
    """Un travail de recette réservé par un worker de MODÈLE — il n'aurait jamais dû
    lui être servi (sa famille ne correspond à aucun dépôt de clé)."""


class TravailNonRecette(RuntimeError):
    """Un travail SANS recette réservé par un worker de recettes."""


def est_recette(job: dict) -> bool:
    return bool((job.get("payload") or {}).get("recipe"))


#: Arrêts qui disent que la recette n'a PAS fait son travail, même sans `error` posé :
#: la forme des données a dérivé (le moteur refuse d'écrire des colonnes vides).
_ARRETS_EN_ECHEC = frozenset({"mapping_drift"})
#: Les erreurs d'un reçu de recette-code qui ne disent PAS que le code a échoué : il est
#: allé au bout, ses écritures sont faites, seul son `result` était trop gros pour le
#: reçu (`recipes/code.py`, oto-backend). `partial`, jamais `done` (le reçu l'a perdu).
_ERREURS_NON_FATALES = ("receipt_too_large",)


def issue_du_recu(recu: Optional[dict]) -> str:
    """`done` quand la recette est allée au bout ; `failed` quand le reçu porte une
    ERREUR (outil refusé, arguments invalides, échec répété, code qui a LEVÉ…) ou un
    arrêt d'échec ; `partial` sur une BORNE (pages, budget, temps : elle reprendra).
    Vu en e2e local (28/11/2026) : `invalid_input` non rejouable sortait `partial`.

    L'erreur est lue AVANT l'arrêt : une recette-code qui lève rend `{ok: false,
    error: <trace>}` SANS arrêt (`stopped` None) — lue après, elle sortait `done`
    (19/12/2026 : un appel refusé `tool_not_in_job`, non rattrapé par le code). `ok`
    n'existe que dans le reçu d'une recette-code : son absence (recette déclarative)
    ne dit rien, `ok` faux ou nul dit un échec."""
    recu = recu or {}
    arret = recu.get("stopped")
    erreur = recu.get("error")
    if erreur or ("ok" in recu and not recu["ok"]):
        if arret in _FINS_NATURELLES and str(erreur or "").startswith(_ERREURS_NON_FATALES):
            return "partial"
        return "failed"
    if arret in _FINS_NATURELLES:
        return "done"
    if arret in _ARRETS_EN_ECHEC:
        return "failed"
    return "partial"


def motif_d_echec(recu: Optional[dict]) -> str:
    """Le motif d'un travail conclu en échec, borné à la note : l'arrêt (ou le code du
    refus), puis l'erreur. Une TRACE (plusieurs lignes) se lit par sa fin — l'exception
    est sa dernière ligne, que couper par la tête perdait ; un message d'une ligne (un
    refus qui nomme ses outils) se lit par sa tête."""
    recu = recu or {}
    tete = f"{recu.get('stopped') or recu.get('code') or 'recipe_failed'}: "
    texte = str(recu.get("error") or "").strip()
    place = conclusion._NOTE_MAX - len(tete)
    if len(texte) > place:
        texte = ("…" + texte[-(place - 1):]) if "\n" in texte else (texte[:place - 1] + "…")
    return (tete + texte)[:conclusion._NOTE_MAX]


def ligne_de_comptes(recu: Optional[dict], issue: str) -> str:
    """La note du `run_finish` : l'issue et les COMPTES du reçu, une ligne."""
    recu = recu or {}
    comptes = [f"{k} {v}" for k, v in recu.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)]
    arret = recu.get("stopped")
    morceaux = [f"recette {issue}"] + comptes[:8] + ([f"arrêt : {arret}"] if arret else [])
    return " · ".join(morceaux)[:conclusion._NOTE_MAX]


def traiter(backend, job: dict, file, note, tenu, mcp_factory) -> None:
    """UN travail de recette, de la garde de reprise à la conclusion.

    Les échecs LÈVENT : `worker._un_travail` les rattrape et conclut en échec
    (`conclusion.en_echec` : run clos `failed`, travail rendu en échec, motif nommé).
    """
    p = job.get("payload") or {}
    recette = p.get("recipe") or {}
    jeton = job.get("delegated_token")
    org = p.get("org_id")
    # 1. Jamais rejoué. Un run déjà lié (une tentative précédente l'a ouvert) se clôt
    #    en échec par le chemin commun : on ouvre la session pour pouvoir le fermer.
    if (job.get("attempts") or 1) > 1 or job.get("run_id"):
        if job.get("run_id") and jeton:
            tenu.mcp = mcp_factory(project=p.get("project_id"), org=org, token=jeton)
            tenu.run_id = job["run_id"]
        raise RecetteNonRejouee(
            f"recipe_job_not_replayed: le travail {job.get('id')} (recette "
            f"`{recette.get('slug')}`) a déjà été réservé une fois — une recette n'est "
            "jamais rejouée, ses écritures ont pu être faites. L'échéance suivante, ou "
            "« Exécuter maintenant », la relancera.")
    if not jeton:
        from .worker import SansPorteur
        raise SansPorteur(
            f"le travail {job.get('id')} n'a pas de jeton délégué : personne à "
            "impersonner. Le worker n'a pas d'identité métier à prêter — "
            "reprogramme-le, il partira au nom de qui le demande.")
    def reporter(e: BaseException, code: str) -> bool:
        """Rend le travail à la file (`op=defer`) : rien n'a démarré. False = la file
        ne sait pas reporter (mode direct), l'appelant échoue comme avant."""
        verbe = getattr(file, "defer", None)
        if verbe is None:
            return False
        attente = attente_du_report(e, p.get("_reports"))
        raison = f"{code}: {e}"
        cloture = conclusion.clore(tenu, "blocked", note=f"deferred: {raison}"[
            :conclusion._NOTE_MAX], job_id=job.get("id"), patience_s=PATIENCE_RAPPORT_S,
            file=file)
        rep = conclusion.avec_patience(lambda: verbe(job["id"], attente, raison),
                                       patience_s=PATIENCE_RAPPORT_S, file=file,
                                       job_id=job.get("id"), note=note, quoi="defer",
                                       tenu=tenu)
        note("reporte", code=code, retry_after=attente, run_id=tenu.run_id,
             run_finish=cloture, file=rep)
        return True

    # 2–3. Le bail couvre la recette entière ; un run technique, lié au travail.
    #    Un 429 ICI (limite de débit sur la file ou le MCP) arrive AVANT la recette :
    #    rien n'a tourné, le travail est REPORTÉ — il mourait sur son unique tentative,
    #    réservé jusqu'à l'expiration du bail (22/12/2026, travail 137367 : `run_start`
    #    en 429 lu comme une réponse vide).
    try:
        file.extend(job["id"], lease_seconds=BAIL_S)
        tenu.fin_du_bail = time.monotonic() + BAIL_S
        mcp = tenu.mcp = mcp_factory(project=p.get("project_id"), org=org, token=jeton)
        d = mcp.outil("run_start",
                      {"label": p.get("label") or f"recette {recette.get('slug')}"})
        run_id = tenu.run_id = d.get("run_id")
        if not run_id:
            raise RuntimeError(f"run_start sans run_id : réponse dégradée {str(d)[:200]}")
        file.bind_run(job["id"], run_id)
    except Exception as e:  # noqa: BLE001 — seul le 429 se reporte
        if conclusion.trop_de_requetes(e) and reporter(e, "rate_limited"):
            return
        raise
    note("run", run_id=run_id, repris=False, recette=recette.get("slug"),
         version=recette.get("version"))
    # 4. La recette, côté serveur, sous l'identité du demandeur.
    corps = {"op": "run", "slug": recette.get("slug"), "scope": recette.get("scope") or "org"}
    for cle in ("version", "params", "datastore"):
        if recette.get(cle) is not None:
            corps[cle] = recette[cle]
    try:
        reponse = backend.run_recipe(corps, token=jeton, org=org, run=run_id,
                                     wall_s=ECHEANCE_S)
    except BackendError as e:
        # Refusé AVANT de démarrer (bac à sable plein ou injoignable, route lourde au
        # plafond, limite de débit sans code nommé) : rien n'a tourné, le travail
        # retourne à la file au lieu de mourir sur son unique tentative — avec le
        # `Retry-After` du serveur, sinon un recul qui grandit à chaque report.
        # Un 429 qui NOMME un autre code (`daily_spend_limit`…) reste un échec nommé.
        refus = (e.status, e.code)
        avant = (refus in REFUS_AVANT_DEMARRAGE or refus == INDISPONIBLE
                 or (e.status == 429 and not e.code))
        if avant and reporter(e, e.code or "rate_limited"):
            return
        raise RecetteRefusee(f"{e.code or 'recipe_run_failed'}: {e}") from e
    recu = reponse.get("receipt") if isinstance(reponse, dict) else None
    if not isinstance(recu, dict):
        # Sans reçu, rien ne dit ce que la recette a fait : jamais un `done` par défaut.
        raise RecetteRefusee(f"recipe_receipt_missing: réponse sans reçu "
                             f"{str(reponse)[:200]}")
    # 5–6. L'issue, la clôture, la conclusion.
    issue = issue_du_recu(recu)
    ligne = ligne_de_comptes(recu, issue)
    cloture = conclusion.clore(tenu, issue, note=ligne, job_id=job.get("id"),
                               patience_s=PATIENCE_RAPPORT_S, file=file)
    resultat = {"recipe_receipt": recu, "outcome": issue}
    note("resultat", outcome=issue, run_id=run_id, run_finish=cloture, resultat=resultat)
    # Un reçu en échec conclut le travail en échec (alertes, historique) — avec l'erreur
    # du reçu, jamais un succès qui la cacherait.
    erreur = None
    if issue == "failed":
        erreur = motif_d_echec(recu)
    # Le travail est FAIT : ses rapports refusés en 429 se rejouent (jamais la recette),
    # le bail prolongé d'autant. Un refus qui reste se dit en erreur, sans rien rejouer.
    conclusion.rendre(file, job["id"], ok=issue != "failed", error=erreur, run_id=run_id,
                      result=resultat, note=note, patience_s=PATIENCE_RAPPORT_S,
                      tenu=tenu)
