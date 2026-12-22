"""Le troisième contrat : la face MCP du backend — outils, gates et rédaction inclus.

Client streamable-http minimal (initialize → Mcp-Session-Id → tools/list,
tools/call), porté du harnais de campagne (`mcp_oto.py`), en requests. Ce qui
compte n'est pas ce qu'il fait mais ce qu'il N'A PAS à faire : credential, RBAC,
activation, rédaction de champs, journal d'audit — tout est appliqué CÔTÉ SERVEUR
au passage de l'appel, parce que ce client est un client comme un autre.

⚠️ Une session MCP ne survit pas au REDÉPLOIEMENT du service : le serveur ne la
connaît plus (`-32600` « Session not found ») et tous les appels suivants
échouent d'un coup. L'agent, lui, lit ça comme une réponse — il l'annonce
poliment et conclut : job « done » sans écriture, donc jamais rejoué, et la
ligne reste « à traiter » sans que personne ne le sache (2 fiches perdues en
silence le 28/08). La session se ROUVRE donc ici, une seule fois par appel, et
l'appel est rejoué ; si la réouverture échoue, on LÈVE — le job échoue et le
backend le rejoue, ce qui est la seule issue honnête.

Tout ce qui revient du serveur se décode en UTF-8 EXPLICITEMENT (28/08/2026) : le
flux SSE arrive en `text/event-stream` SANS charset, et requests applique alors le
défaut HTTP des `text/*` — ISO-8859-1 — donc « é » ressortait en « Ã© ». Le modèle
RECOPIE ses résultats d'outils : la corruption finissait dans les fiches produites.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Callable, Optional

import requests  # noqa: F401 — la forme des kwargs

from .agent_runtime import serialize
from .contenu_outil import Image, lire
from .deadline import delete_with_deadline, post_with_deadline
from .descriptions import borne as _borne, reglage as _reglage_descriptions

logger = logging.getLogger("oto_runner")

_TIMEOUT = (10, 180)
#: Le mur d'un appel ordinaire (et de l'initialize, du tools/list).
MUR_APPEL_S = 300
#: Les outils qui exécutent une RECETTE, sous leurs deux préfixes servis.
OUTILS_RECETTE = frozenset({"oto_recipe", "tulina_recipe"})
#: Le plafond de durée d'une recette-code côté backend (`recipes/code.MAX_SECONDES`).
RECETTE_MAX_S = 600
#: Au-dessus du `max_seconds` de la recette : la borne de dernier recours du backend
#: (`_borne_s` : + 5 s de grâce du pont + 15 s de marge + l'attente d'une place, 0 par
#: défaut, + l'ouverture sur la ferme, ~30 s) ARRIVE AVANT ce mur, et le modèle lit son
#: `recipe_timeout` net plutôt qu'une coupure du transport.
MARGE_RECETTE_S = 90
#: Le bail est porté à « mur + ceci » avant un appel long : le heartbeat ne bat qu'aux
#: écritures du fil, et un appel plus long que le bail (600 s) laisserait un pair
#: re-réserver le travail pendant que la recette tourne encore.
MARGE_BAIL_S = 120
#: La fermeture d'une session est une politesse envers le serveur, jamais une étape du
#: travail : quelques secondes au plus, puis on passe (cf. `McpSession.fermer`).
_TIMEOUT_FERMETURE = (3, 5)
_MUR_FERMETURE_S = 8
# La signature d'une session que le serveur ne connaît plus : son message, et le
# code JSON-RPC qu'il rend quand l'en-tête `Mcp-Session-Id` est refusé. Un
# `-32600` (« Invalid Request ») n'a de toute façon jamais été exécuté : le
# rejouer après réouverture ne peut pas doubler une écriture.
_SESSION_PERDUE = re.compile(r"session not found|missing session id", re.I)
_CODE_REQUETE_INVALIDE = -32600


def _session_perdue(d: dict) -> bool:
    """La réponse dit-elle que notre session n'existe plus côté serveur ?"""
    err = (d or {}).get("error")
    if isinstance(err, dict) and (err.get("code") == _CODE_REQUETE_INVALIDE
                                  or _SESSION_PERDUE.search(str(err.get("message")
                                                                or ""))):
        return True
    return bool(_SESSION_PERDUE.search(str((d or {}).get("_brut") or "")))


def _utf8(r) -> str:
    """Le corps d'une réponse du serveur, décodé en UTF-8 — quoi qu'annoncent les
    en-têtes. `r.text` ne convient pas : il suit le charset déclaré, et le flux
    SSE n'en déclare AUCUN. `errors="strict"` : un corps qui n'est pas de l'UTF-8
    est un échec NET, jamais des remplacements muets au milieu d'une fiche."""
    try:
        return r.content.decode("utf-8")
    except UnicodeDecodeError as e:
        raise RuntimeError(
            f"réponse MCP non décodable en UTF-8 (octet {e.start}, {e.reason}) — "
            f"content-type « {r.headers.get('Content-Type', '?')} »") from e


#: Ce qu'un agent ne choisit JAMAIS, même si le schéma l'accepte.
#:
#: ⚠️ Ces deux-là ne sont pas des options d'appel : ce sont des réglages de CYCLE
#: DE VIE du tableau. Le paramètre passé à la réservation l'emporte sur ce que le
#: schéma déclare **et s'applique à toute la table**, pas à la ligne réservée.
#:
#: Mesuré le 07/09/2026 sur nos journaux : le modèle les pose de lui-même —
#: `lease_s` 812 fois, `max_claims` 209 fois — en lisant le schéma de l'outil et
#: en choisissant. Il n'invente rien : la porte lui est ouverte. Côté plateforme,
#: la mesure est pire encore : `max_claims` a ARMÉ une garde sur 322 tableaux qui
#: n'en déclarent aucune, 219 fois, toujours à la même valeur — des lignes ont pu
#: sortir de files où rien n'aurait dû les faire sortir.
#:
#: La plateforme a borné le dégât (le paramètre ne peut plus qu'assouplir). Ceci
#: est l'autre couche, et c'est la bonne pour ce défaut : **un réglage
#: irréversible ne doit pas être OFFERT au modèle**, pas seulement rendu
#: inoffensif. Mesurer et empêcher se ressemblent dans un compte rendu, jamais
#: dans les faits.
#:
#: Retiré, jamais réécrit : le serveur applique alors la déclaration du tableau,
#: qui est son domicile. Et le retrait se DIT — un paramètre qu'on enlève en
#: silence ferait chercher longtemps pourquoi la consigne semble ignorée.
_JAMAIS_AU_MODELE = {
    "data_claim_next": ("max_claims", "lease_s"),
}


#: Les jetons de CONTEXTE que le runner pose lui-même depuis le travail. Ils
#: sont retirés du schéma servi au modèle : un paramètre tendu à un modèle est
#: un paramètre qu'il remplit. Mesuré le 08/09/2026 — `_org` inventé quinze fois
#: sur quatre-vingt-un appels d'outil, et, sur un autre banc, une organisation
#: nommée de toutes pièces dans le compte rendu d'un agent (« l'organisation
#: <nom> (org <n>) »), suivie d'une fiche qui a l'air d'en être une. Le modèle
#: ne ment pas : il complète une forme qu'on lui a tendue. Ce qu'il ne voit pas,
#: il ne peut pas l'inventer.
#:
#: ⚠️ Un jeton ajouté ici DOIT être posé par `call()` — sinon on retire une
#: capacité au lieu d'une occasion de se tromper.
_POSES_PAR_LE_RUNNER = ("_org", "_project", "_run_id", "_group", "_instance")

#: `_group` est un jeton de contexte que le runner ne pose JAMAIS : un agent de
#: flotte travaille dans l'org de sa flotte, sans équipe. Il sort du schéma
#: servi pour la même raison que `_org`, et s'il arrive quand même, il est
#: RETIRÉ. Mesuré le 09/09/2026 (mode direct, jetable 634, passe D) : le modèle
#: a posé `_group=226` — l'org, recopiée dans le champ voisin — et l'écriture
#: de la fiche a été refusée (« groupe inconnu »), la ligne est restée en D.
#:
#: `_instance` pareil, le 11/09/2026 : 29 appels d'une passe E portaient un
#: `_instance` inventé, tous refusés. Un agent de flotte n'a pas d'instance à
#: nommer — le contexte est celui du travail, et le runner le pose.
_RETIRES_SANS_ETRE_POSES = ("_group", "_instance")


def _sans_jetons_de_contexte(schema: dict) -> dict:
    """Le schéma d'un outil, privé des jetons que le runner pose lui-même.

    Copie : le catalogue est mis en cache pour toute la session et `_declares`
    le relit pour savoir QUOI poser — le muter aveuglerait le poseur."""
    props = schema.get("properties") or {}
    if not any(j in props for j in _POSES_PAR_LE_RUNNER):
        return schema
    net = dict(schema)
    net["properties"] = {k: v for k, v in props.items()
                         if k not in _POSES_PAR_LE_RUNNER}
    if schema.get("required"):
        net["required"] = [r for r in schema["required"]
                           if r not in _POSES_PAR_LE_RUNNER]
    return net


#: La description d'un outil servie au modèle est bornée outil par outil, par le réglage du travail
#: (`descriptions.py` : `data_write` entière, les autres à 1 024 quand la déclaration se tait).
#: Mesuré le 11/09/2026 : l'API Mistral accepte au moins 65 536 caractères ; l'ancienne coupe muette
#: à 1 024 masquait les règles de `data_write`. Une description coupée est DITE au journal du travail
#: (`descriptions_outils`).


_ENV_ATTENTE_BAC = "OTO_RUNNER_SANDBOX_WAIT_S"
#: L'attente totale d'une place dans le bac à sable, par appel. Sous le bail du travail
#: (600 s, prolongé entre les tours) avec de la marge. Une recette tient sa place au plus
#: son `max_seconds` (120 s par défaut côté backend, 600 s au plus) : 180 s couvre le
#: cas courant ; au-delà, le refus remonte au modèle comme avant.
ATTENTE_BAC_DEFAUT = 180
#: Le plafond du réglage : la moitié du bail (600 s). Pendant l'attente, aucun tour ne
#: prolonge le bail ; au-delà, la ligne pourrait expirer et être reprise par un pair
#: pendant que ce worker attend encore. Un réglage plus haut LÈVE.
ATTENTE_BAC_PLAFOND = 300
_PAUSE_BAC_MIN, _PAUSE_BAC_MAX = 2, 60


def attente_bac_max() -> int:
    """`OTO_RUNNER_SANDBOX_WAIT_S`, sinon le défaut. `0` = ne jamais attendre. Une
    valeur illisible, ou au-delà de `ATTENTE_BAC_PLAFOND`, LÈVE : une attente qu'on
    croit réglée et qui ne l'est pas ne se voit pas."""
    brut = os.environ.get(_ENV_ATTENTE_BAC, "").strip()
    if not brut:
        return ATTENTE_BAC_DEFAUT
    if not brut.isdigit():
        raise ValueError(f"{_ENV_ATTENTE_BAC} = {brut!r} : un entier ≥ 0 est attendu")
    if int(brut) > ATTENTE_BAC_PLAFOND:
        raise ValueError(f"{_ENV_ATTENTE_BAC} = {brut} : au plus {ATTENTE_BAC_PLAFOND} s, "
                         "sous le bail du travail")
    return int(brut)


def mur_d_appel(name: str, arguments: dict) -> int:
    """Le mur horloge d'un appel d'outil. Une recette tourne jusqu'à son `max_seconds`
    (600 s au plus) côté backend : coupée à 300 s par le transport, elle perdait ses
    écritures en cours (Pipecorn, run c68f52fa, 17/12/2026 : des lots `data_write` de
    200 lignes). Un appel de recette reçoit donc la durée DÉCLARÉE par une recette en
    ligne (`recipe.limits.max_seconds`), sinon le plafond — un `run` par `slug` ne porte
    pas son corps, et le backend borne de toute façon chaque recette à SA durée — plus
    `MARGE_RECETTE_S`. Jamais moins que l'ordinaire. Les autres outils gardent 300 s."""
    if name not in OUTILS_RECETTE:
        return MUR_APPEL_S
    recette = (arguments or {}).get("recipe")
    limites = recette.get("limits") if isinstance(recette, dict) else None
    declare = limites.get("max_seconds") if isinstance(limites, dict) else None
    if not isinstance(declare, int) or isinstance(declare, bool) or declare <= 0:
        declare = RECETTE_MAX_S
    return max(MUR_APPEL_S, min(declare, RECETTE_MAX_S) + MARGE_RECETTE_S)


def _bac_occupe(d) -> Optional[int]:
    """Le délai à attendre si `d` est un refus `sandbox_busy` du backend, sinon None.
    Lu sur l'erreur MCP (`error.data = {code, retry_after_seconds}`) ou, à défaut, sur
    le message ou le texte du résultat, qui commencent par `sandbox_busy`."""
    if not isinstance(d, dict):
        return None
    err = d.get("error") if isinstance(d.get("error"), dict) else {}
    donnees = err.get("data") if isinstance(err.get("data"), dict) else {}
    occupe = donnees.get("code") == "sandbox_busy" or \
        str(err.get("message") or "").startswith("sandbox_busy")
    if not occupe:
        res = d.get("result") if isinstance(d.get("result"), dict) else {}
        if res.get("isError"):
            for bloc in res.get("content") or ():
                if isinstance(bloc, dict) and "sandbox_busy" in str(bloc.get("text") or "")[:200]:
                    occupe = True
                    break
    if not occupe:
        return None
    try:
        delai = int(donnees.get("retry_after_seconds") or 10)
    except (TypeError, ValueError):
        delai = 10
    return max(_PAUSE_BAC_MIN, min(delai, _PAUSE_BAC_MAX))


class McpTropDeRequetes(RuntimeError):
    """Le serveur MCP a répondu HTTP 429 (limite de débit) : la requête n'a PAS été
    servie. Levée par les appels DIRECTS (`outil` : run_start, run_finish…) et par
    l'ouverture de session — jamais dans la boucle d'un modèle, qui garde son
    comportement. `retry_after` : l'en-tête `Retry-After` en secondes, None s'il n'y
    est pas (22/12/2026 : le travail 137367 a lu un 429 au corps vide comme un
    `run_start` « sans run_id », et il est mort sur son unique tentative)."""

    def __init__(self, message: str, retry_after: Optional[int] = None):
        super().__init__(message)
        self.status = 429
        self.retry_after = retry_after


def _retry_after(entetes) -> Optional[int]:
    """`Retry-After` en secondes entières (≥ 0), None s'il manque ou n'est pas un
    nombre (une date HTTP n'est pas lue : le recul borné de l'appelant s'applique)."""
    try:
        brut = (entetes or {}).get("Retry-After")
        return max(0, int(float(brut))) if brut is not None else None
    except (TypeError, ValueError):
        return None


class McpSession:
    """Une session MCP réutilisable — le transport d'outils de la boucle."""

    def __init__(self, url: Optional[str] = None, token: Optional[str] = None,
                 project: Optional[int] = None, run_id: Optional[str] = None,
                 org: Optional[int] = None, descriptions: Optional[dict] = None):
        # La borne des descriptions servies, réglée par le travail ; une forme fausse lève ICI.
        self._descriptions = _reglage_descriptions(descriptions)
        self.url = url or os.environ.get("OTO_MCP_URL", "https://mcp.oto.cx/mcp")
        self.token = (token or os.environ.get("OTO_TOKEN", "")).strip()
        # Les jetons de contexte d'appel (ADR 0038) : posés sur CHAQUE appel de
        # travail — le projet résout l'org et les identités, le run corrèle le
        # journal. C'est le worker qui les porte, pas le modèle.
        self.project = project
        self.org = org      # l'org de la MISSION — sert les tools qui déclarent
        # `_org` mais pas `_project` (oto_procedure : une doctrine d'org se
        # charge dans SON org, pas dans l'org maison du jeton)
        self.run_id = run_id
        self.session: Optional[str] = None
        #: Le statut HTTP et le `Retry-After` de la DERNIÈRE réponse : `outil` et
        #: `_ouvrir` y lisent un 429, que le corps (souvent vide) ne dit pas.
        self.dernier_statut: Optional[int] = None
        self.dernier_retry_after: Optional[int] = None
        self._n = 0
        self._props: Optional[dict] = None   # tool → propriétés d'entrée déclarées
        self._outils: Optional[list] = None  # le tools/list de la session, lu UNE fois
        self._lectures: Optional[frozenset] = None  # les outils DÉCLARÉS en lecture seule
        # Le mur et le read timeout du POST en cours : `MUR_APPEL_S` sauf pendant un
        # appel de recette (cf. `mur_d_appel`).
        self._mur_s = MUR_APPEL_S
        self._lire_s = _TIMEOUT[1]
        #: `prolonger(secondes)` : porte le bail du travail à au moins `secondes`, posé
        #: par le worker. None (relais, tests) = pas de bail à tenir.
        self.prolonger: Optional[Callable[[int], None]] = None
        self._ouvrir()

    def _post(self, corps: dict, avec_entetes: bool = False):
        entetes = {"Authorization": f"Bearer {self.token}",
                   "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self.session:
            entetes["Mcp-Session-Id"] = self.session
        if corps.get("method") == "initialize" and self.org is not None:
            # La boîte à outils d'une session se calcule au HANDSHAKE : sans cet
            # en-tête, elle suit l'org maison du compte porteur, pas celle de la
            # mission (#1058 : la maison a basculé 2 → 226 le 22/09, et les
            # connecteurs de toutes les flottes ont disparu ~2h). Le backend
            # vérifie l'appartenance ; il ne le lit qu'à l'initialize — les appels
            # portent déjà leur org en `_org`, c'est elle qui fait foi ensuite.
            entetes["X-Oto-Org"] = str(self.org)
        r = post_with_deadline(self.url, json=corps, headers=entetes,
                               timeout=(_TIMEOUT[0], self._lire_s), wall_s=self._mur_s)
        self.dernier_statut = getattr(r, "status_code", None)
        self.dernier_retry_after = (_retry_after(getattr(r, "headers", None))
                                    if self.dernier_statut == 429 else None)
        brut = _utf8(r)
        charge = "".join(l[5:].strip() for l in brut.splitlines()
                         if l.startswith("data:")) or brut
        try:
            data = json.loads(charge) if charge.strip() else {}
        except Exception:  # noqa: BLE001
            data = {"_brut": charge[:400]}
        return (r.headers, data) if avec_entetes else data

    def _ouvrir(self):
        # L'ancien id part AVANT le premier POST : un serveur qui refuse une
        # session inconnue refuserait aussi l'initialize qui la porte.
        self.session = None
        # Un 502 pendant l'initialize rendait une session MUETTE (session id
        # absent avalé) : tous les appels suivants mouraient en « Missing
        # session ID » cryptique (vécu, nuit du 15/08). Trois essais espacés,
        # puis un échec NET — le retry de job fait le reste.
        import time as _t
        for essai in range(3):
            self._n += 1
            entetes, _ = self._post(
                {"jsonrpc": "2.0", "id": self._n, "method": "initialize",
                 "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": {"name": "oto-runner", "version": "0.1"}}},
                avec_entetes=True)
            self.session = entetes.get("mcp-session-id") or entetes.get("Mcp-Session-Id")
            if self.session:
                self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
                return
            if self.dernier_statut == 429:
                # Limite de débit : rien n'a été servi. L'appelant décide (un travail
                # de recette se REPORTE) ; insister ici ne ferait qu'ajouter du débit.
                raise McpTropDeRequetes("initialize MCP → 429 (limite de débit)",
                                        self.dernier_retry_after)
            _t.sleep(5 * (essai + 1))
        raise RuntimeError(
            "initialize MCP sans session id après 3 essais — backend indisponible ?")

    def fermer(self) -> None:
        """Ferme la session côté serveur : `DELETE` sur l'URL MCP, avec son
        `Mcp-Session-Id` et le même jeton (spec Streamable HTTP, « Session Management »).

        Pourquoi : le runner ouvre une session par travail et n'en fermait aucune.
        Côté serveur, chaque session garde sa mémoire (quelques Mo, `tools/list`
        compris) jusqu'à sa fermeture pour inactivité — une flotte en laissait une
        par travail, pendant toute la borne d'inactivité.

        Idempotente : l'id part AVANT la requête, un second appel ne fait rien.
        Ne lève JAMAIS : elle tourne dans le `finally` d'un travail, et une
        fermeture ratée ne doit ni masquer la vraie erreur du travail ni en
        fabriquer une. Un 404 (session déjà oubliée : redéploiement, inactivité)
        ou un 405 (serveur qui ne ferme pas sur demande) se dit en DEBUG ; tout
        autre refus, ou une erreur réseau, en WARNING — le serveur la fermera de
        toute façon à l'inactivité."""
        session, self.session = self.session, None
        if not session:
            return
        try:
            r = delete_with_deadline(
                self.url, headers={"Authorization": f"Bearer {self.token}",
                                   "Mcp-Session-Id": session},
                timeout=_TIMEOUT_FERMETURE, wall_s=_MUR_FERMETURE_S)
        except Exception as e:  # noqa: BLE001 — cf. docstring ; jamais en silence
            logger.warning("session MCP %s… non fermée (%s : %s) — le serveur la "
                           "fermera à l'inactivité", session[:8], type(e).__name__, e)
            return
        if r.status_code in (404, 405):
            logger.debug("session MCP %s… : DELETE → %s (déjà oubliée, ou fermeture "
                         "sur demande non servie)", session[:8], r.status_code)
        elif r.status_code >= 400:
            logger.warning("session MCP %s… : DELETE refusé (%s) — le serveur la "
                           "fermera à l'inactivité", session[:8], r.status_code)
        else:
            logger.debug("session MCP %s… fermée", session[:8])

    # ── le contrat ToolTransport de la boucle ────────────────────────────────
    def schemas(self, names: frozenset) -> list[dict]:
        """Les schémas de l'allowlist, au format modèle — lus du tools/list de la
        session (donc déjà filtrés par la visibilité du COMPTE du worker : deux
        crans, le compte puis l'allowlist du job)."""
        if self._outils is None:
            # Une session vit un travail : le catalogue se lit UNE fois, et sert
            # aux schémas comme au relevé d'écart (`catalogue`).
            self._n += 1
            d = self._post({"jsonrpc": "2.0", "id": self._n,
                            "method": "tools/list", "params": {}})
            outils = (d.get("result") or {}).get("tools")
            if not outils:
                # Un tools/list qui échoue (502 en vol) laissait un cache VIDE :
                # le fail-safe ne posait plus AUCUN jeton, et le job mourait plus
                # loin sur une erreur MÉTIER trompeuse (« Aucune doctrine (scope
                # org) », vécu — jamais rejouée car non transitoire). Échec NET
                # ici : le retry de job repart d'une session saine.
                raise RuntimeError(
                    f"tools/list vide ou en erreur ({str(d)[:120]}) — session dégradée")
            self._outils = list(outils)
        out = []
        self._props = {}
        # Ce que chaque outil DÉCLARE faire, tel que le serveur le sert : l'annotation
        # standard du protocole `readOnlyHint`, posée par oto sur un outil dont TOUTES
        # les opérations lisent. Absente ou fausse : l'outil n'est pas une lecture — on
        # ne déduit jamais un effet de l'absence d'annotation.
        self._lectures = frozenset(
            t.get("name") for t in self._outils
            if t.get("name") and (t.get("annotations") or {}).get("readOnlyHint") is True)
        self.descriptions_servies = []
        for t in self._outils:
            props = ((t.get("inputSchema") or {}).get("properties") or {})
            self._props[t.get("name") or ""] = frozenset(props)
            if t.get("name") in names:
                desc = t.get("description") or ""
                servie = _borne(t["name"], self._descriptions, len(desc))
                self.descriptions_servies.append(
                    {"outil": t["name"], "longueur": len(desc), "servie": servie})
                out.append({"name": t["name"],
                            "description": desc[:servie],
                            "input_schema": _sans_jetons_de_contexte(
                                t.get("inputSchema")
                                or {"type": "object", "properties": {}})})
        return out

    def catalogue(self) -> frozenset:
        """TOUS les noms d'outils que la session voit — pour dire, au journal du
        travail, l'ÉCART entre ce que l'instruction nomme et ce que l'allowlist
        autorise. 06/09/2026 : « avec `oto_procedure` » dans l'instruction,
        `oto_procedure` absent de `tools` — et l'agent n'a jamais lu la consigne."""
        if self._props is None:
            self.schemas(frozenset())
        return frozenset(self._props)

    def en_lecture(self, name: str) -> bool:
        """L'outil se DÉCLARE-t-il en lecture seule (`readOnlyHint`) dans le tools/list
        de la session ? Sert la reprise d'un tour coupé (`agent_runtime`) : seule une
        lecture s'y exécute."""
        if self._lectures is None:
            self.schemas(frozenset())
        return name in self._lectures

    def _declares(self, name: str) -> frozenset:
        """Les propriétés d'entrée DÉCLARÉES par ce tool. C'est ce qui rend la
        pose des jetons de contexte SÉLECTIVE : ils sont advertisés par tool
        (ADR 0038), et les poser à l'aveugle fait refuser l'appel ENTIER à la
        validation — vécu au premier vol de flotte : `oto_procedure` ne déclare
        pas `_project`, 4 jobs en échec avant une seule ligne traitée. Un tool
        absent du cache ne reçoit AUCUN jeton (un appel sans contexte vaut
        mieux qu'un refus)."""
        if self._props is None:
            self.schemas(frozenset())
        return self._props.get(name, frozenset())

    def call(self, name: str, arguments: dict) -> tuple[str, bool, tuple[Image, ...]]:
        """UN appel d'outil → (texte pour le fil, is_error, images). Les jetons de
        contexte sont posés ici — le modèle n'a pas à les connaître.

        ⚠️ TOUS les blocs du résultat sont lus (`contenu_outil.lire`) : on ne
        gardait que le premier bloc texte, et l'image de `web_image` n'atteignait
        jamais le modèle (#32). Un bloc que le runner ne sait pas transporter lève
        `BlocNonGere` — l'appel échoue en le nommant, il n'est jamais amputé."""
        args = dict(arguments or {})
        for interdit in _JAMAIS_AU_MODELE.get(name, ()):
            if args.pop(interdit, None) is not None:
                logger.warning(
                    "%s : `%s` posé par le modèle a été RETIRÉ — le cycle de vie "
                    "d'un tableau se déclare à son schéma, pas dans un appel",
                    name, interdit)
        for jeton in _RETIRES_SANS_ETRE_POSES:
            if args.pop(jeton, None) is not None:
                logger.warning(
                    "%s : `%s` posé par le modèle a été RETIRÉ — un agent de "
                    "flotte travaille dans l'org de sa flotte, sans équipe",
                    name, jeton)
        declares = self._declares(name)
        if declares:
            # Un jeton de contexte que l'outil ne DÉCLARE pas ne lui sert à rien et le
            # fait refuser (pydantic `unexpected_keyword_argument`). Mesuré du 03 au
            # 09/11/2026 : 34 `oto_recipe` refusés pour un `_project` posé par le modèle
            # (« 793 », en chaîne), surtout un même agent à chaque passage. Il est
            # retiré, jamais transmis. Schéma inconnu (`declares` vide) : on ne
            # retire rien, faute de savoir.
            #
            # `org` (sans tiret bas) en est : le runner ne le pose jamais, c'est le
            # modèle qui recopie `_org` dans le champ voisin (`org='196'` sur
            # `oto_trigger`, qui ne déclare que `_org` : « unexpected keyword
            # argument 'org' »). Retiré SEULEMENT si l'outil ne le déclare pas :
            # un outil qui déclare vraiment `org` le reçoit.
            for jeton in ("_project", "_run_id", "_org", "org"):
                if jeton not in declares and args.pop(jeton, None) is not None:
                    logger.warning("%s : `%s` posé par le modèle a été RETIRÉ — l'outil "
                                   "ne le déclare pas", name, jeton)
        if self.project is not None and "_project" in declares:
            args.setdefault("_project", self.project)
        if self.org is not None and "_org" in declares:
            # ⚠️ L'org est posée dès que le tool la DÉCLARE, même s'il déclare
            # aussi `_project`. La règle d'avant ne la posait que faute de
            # projet, en supposant qu'un projet résout son org. Mesuré le
            # 07/09/2026 sur 333 travaux : c'est FAUX pour `data_claim_next`.
            # Le projet (219) était bien transmis, et l'appel se résolvait quand
            # même dans l'org du jeton (2 « Otomata Admin ») au lieu de celle de
            # la mission (226) — refus, puis le modèle relisait l'erreur et
            # reposait `_org` lui-même au tour suivant. UN TOUR PERDU PAR FICHE,
            # 333 fois sur 333, soit 13 % de tous les appels d'outil.
            #
            # Un jeton redondant coûte quelques octets ; le déduire coûtait un
            # aller-retour de modèle complet, à chaque ligne.
            #
            # ⚠️ IMPOSÉE, et non `setdefault` — renversement du 08/09/2026, sur
            # mesure et non sur relecture. La règle d'avant laissait au modèle
            # un `_org` explicite, au motif que « viser ailleurs doit rester
            # possible ». C'était défendable tant que personne ne l'avait
            # exercé. Le premier passage en mode file l'a exercé : le modèle a
            # posé un `_org` INVENTÉ — une organisation dont il n'est membre
            # d'aucune — quinze fois sur quatre-vingt-un appels d'outil, et le `setdefault`
            # a respecté son invention. Il n'a pas visé une autre org : il a
            # rempli un champ qu'on lui tendait, avec une valeur plausible.
            #
            # Un agent de flotte travaille dans l'org de sa flotte. Le besoin de
            # viser ailleurs n'a jamais été exercé volontairement ; l'accident,
            # lui, l'a été 15 fois au premier essai. Même traitement que
            # `max_claims` et `lease_s` : ce que le runner sait, le modèle ne le
            # choisit pas.
            pose = args.get("_org")
            if pose is not None and pose != self.org:
                logger.warning(
                    "%s : `_org`=%r posé par le modèle a été REMPLACÉ par %r — "
                    "un agent de flotte travaille dans l'org de sa flotte",
                    name, pose, self.org)
            args["_org"] = self.org
        if self.run_id is not None and "_run_id" in declares:
            args.setdefault("_run_id", self.run_id)
        self._n += 1
        corps = {"jsonrpc": "2.0", "id": self._n, "method": "tools/call",
                 "params": {"name": name, "arguments": args}}
        mur = mur_d_appel(name, args)
        if mur == MUR_APPEL_S:
            d = self._appeler(name, corps)
        else:
            self._mur_s, self._lire_s = mur, mur
            try:
                d = self._appeler(name, corps)
            finally:
                self._mur_s, self._lire_s = MUR_APPEL_S, _TIMEOUT[1]
        res = (d or {}).get("result") or {}
        texte, images = lire(res.get("content"))
        if res.get("isError"):
            return texte or serialize(res), True, images
        if res.get("structuredContent") is not None:
            return serialize(res["structuredContent"]), False, images
        if res.get("content"):
            return texte, False, images
        err = d.get("error")
        if err:
            return serialize(err), True, ()
        return serialize(d), False, ()

    def _appeler(self, name: str, corps: dict):
        """Le POST d'un `tools/call`, avec sa réouverture de session et son attente du bac
        à sable."""
        d = self._poster_outil(corps)
        if _session_perdue(d):
            # UNE réouverture par appel, jamais une boucle : `_ouvrir` lève
            # après 3 initialize muets, et le job échoue — c'est voulu. Laisser
            # l'erreur revenir au modèle ferait conclure « done » sans écriture.
            logger.warning("session MCP perdue sur %s : réouverture", name)
            # L'initialize garde le mur ordinaire, même pendant un appel de recette.
            mur, lire_s = self._mur_s, self._lire_s
            self._mur_s, self._lire_s = MUR_APPEL_S, _TIMEOUT[1]
            try:
                self._ouvrir()
            finally:
                self._mur_s, self._lire_s = mur, lire_s
            logger.info("session MCP rouverte après « Session not found » — "
                        "%s rejoué", name)
            self._n += 1
            d = self._poster_outil(dict(corps, id=self._n))
            if _session_perdue(d):
                raise RuntimeError(
                    f"session MCP rouverte mais {name} reste refusé "
                    f"({str((d or {}).get('error') or d)[:200]}) — le job échoue "
                    "pour être rejoué")
        return self._attendre_le_bac(name, corps, d)

    def _poster_outil(self, corps: dict):
        """Un POST d'appel d'outil. Plus long que l'ordinaire (une recette), il porte
        D'ABORD le bail du travail au-delà de son mur : le heartbeat ne bat qu'entre les
        tours. Un échec de prolongation est toléré, comme au heartbeat de la boucle."""
        if self._mur_s > MUR_APPEL_S and self.prolonger is not None:
            try:
                self.prolonger(self._mur_s + MARGE_BAIL_S)
            except Exception as e:  # noqa: BLE001
                logger.warning("prolongation du bail avant un appel de %ss tolérée : %s",
                               self._mur_s, e)
        return self._post(corps)

    def _attendre_le_bac(self, name: str, corps: dict, d):
        """Le bac à sable du backend est plein (429 `sandbox_busy`) : rien n'a été lancé.
        Le runner ATTEND le `Retry-After` et rejoue, jusqu'à `attente_bac_max()` secondes
        au total. Rendu au modèle, ce refus lui faisait réessayer à chaque tour : un tour
        de modèle payé par tentative, pour une place qui se libère seule (une recette
        tient sa place au plus son `max_seconds`). Le délai épuisé, le refus remonte tel
        quel au modèle. Rejouer est sûr : un `sandbox_busy` n'a rien exécuté."""
        budget = attente_bac_max()
        attendu = 0
        delai = _bac_occupe(d)
        while delai is not None and attendu < budget:
            pause = min(delai, budget - attendu)
            logger.info("%s : bac à sable occupé (sandbox_busy), attente %ss "
                        "(%ss déjà attendues sur %ss)", name, pause, attendu, budget)
            time.sleep(pause)
            attendu += pause
            self._n += 1
            d = self._poster_outil(dict(corps, id=self._n))
            delai = _bac_occupe(d)
        if delai is not None:
            logger.warning("%s : bac à sable toujours occupé après %ss, refus rendu "
                           "au modèle", name, attendu)
        elif attendu:
            logger.info("%s : place obtenue dans le bac à sable après %ss", name, attendu)
        return d

    def outil(self, name: str, arguments: Optional[dict] = None) -> dict:
        """Appel direct hors boucle (run_start, run_finish…) — rend le payload.
        Un HTTP 429 LÈVE `McpTropDeRequetes` : son corps vide se lisait `{}`, un
        succès sans contenu."""
        texte, is_error, images = self.call(name, arguments or {})
        if self.dernier_statut == 429:
            raise McpTropDeRequetes(f"{name} → 429 (limite de débit) : {texte[:200]}",
                                    self.dernier_retry_after)
        if images:
            raise RuntimeError(f"{name} : {len(images)} image(s) rendue(s) à un appel "
                               "direct, qui ne lit que du JSON")
        try:
            data = json.loads(texte)
        except Exception:  # noqa: BLE001
            data = {"_texte": texte}
        if is_error:
            raise RuntimeError(f"{name} : {texte[:300]}")
        return data
