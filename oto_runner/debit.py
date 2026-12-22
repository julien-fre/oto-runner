"""La limite de débit du proxy devant le backend : un 429 qui s'ATTEND.

Caddy, devant le backend, limite le débit par IP (600 requêtes par minute). Tous les
workers d'une box partagent son IP : aux heures pleines, la box entière la dépasse
ensemble. Le refus est un 429 au corps VIDE, avec un `Retry-After` ; la requête n'a pas
atteint le backend, rien n'a été servi. La rejouer ne double donc rien.

Avant le 22/12/2026, ce 429 tombait dans le chemin des refus : `reserve`/`meter` le
lisaient comme un budget épuisé (agent mort au tour 25), le client MCP le rendait au
modèle comme un résultat `{}`. Ici, il s'attend, à la source (le transport), pour tous
les appels d'un coup.

Un 429 du BACKEND (corps JSON qui nomme un code : `daily_spend_limit`, `sandbox_busy`…)
n'est PAS concerné : c'est une décision, que son appelant traite.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

logger = logging.getLogger("oto_runner")

#: Attentes successives (s) ; au-delà, la dernière se répète. Le `Retry-After` du proxy
#: l'emporte s'il est plus long.
ATTENTES_S = (5, 10, 20, 30)
#: Attente totale au plus : plus que la fenêtre d'une minute du proxy, bien moins que le
#: bail d'un travail (600 s).
PATIENCE_S = 150


def refus_du_proxy(r) -> bool:
    """Un 429 dont le corps n'est pas un objet JSON qui nomme quelque chose."""
    if getattr(r, "status_code", None) != 429:
        return False
    try:
        d = r.json()
    except Exception:  # noqa: BLE001 — corps vide ou texte : le proxy
        return True
    return not (isinstance(d, dict) and (d.get("error") or d.get("code") or d.get("jsonrpc")))


def _retry_after(r) -> Optional[int]:
    try:
        return int((getattr(r, "headers", None) or {}).get("Retry-After"))
    except (TypeError, ValueError):
        return None


def sous_le_debit(quoi: str, envoyer: Callable[[], object]):
    """`envoyer()` (qui rend une réponse HTTP), rejoué tant que le proxy limite le débit,
    `PATIENCE_S` au plus en tout. Rend la DERNIÈRE réponse : au-delà de la patience, le
    429 remonte à l'appelant, qui le traite comme avant."""
    attendu, n = 0, 0
    while True:
        r = envoyer()
        if not refus_du_proxy(r):
            if n:
                logger.info("%s : servi après %s s de limite de débit", quoi, attendu)
            return r
        pause = max(ATTENTES_S[min(n, len(ATTENTES_S) - 1)], _retry_after(r) or 0)
        if attendu + pause > PATIENCE_S:
            logger.warning("%s : limite de débit du proxy (429) toujours là après %s s",
                           quoi, attendu)
            return r
        logger.warning("%s : limite de débit du proxy (429), nouvel essai dans %s s",
                       quoi, pause)
        time.sleep(pause)
        attendu, n = attendu + pause, n + 1
