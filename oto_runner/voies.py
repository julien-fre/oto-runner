"""Les VOIES : UN processus qui sert PLUSIEURS familles, selon la demande.

Sans `OTO_RUNNER_LANES`, rien de ce module ne tourne : le worker reste celui d'une seule
famille, réglé par son environnement, exactement comme avant (`worker.main`).

Avec `OTO_RUNNER_LANES=anthropic:2,openrouter:2`, le processus tient une VOIE par famille.
Chaque voie garde ce qu'un worker d'une famille avait à lui :
- son SECRET DE MACHINE (`otow_…`) : révoquer une famille ne coupe pas les autres, et la
  présence (`runner_platform_depots`, qui dit une famille « servie ») reste notée sous le
  même secret qu'avant, par la même réservation ;
- ses RÉGLAGES : provider, modèle, hôte, clés d'org seules, mesure par appel, sonde du
  forfait, orgs, moteur `farm`, bail 600/960 s — lus comme avant, mais dans l'environnement
  de SA voie.

L'environnement d'une voie s'écrit `OTO_RUNNER_LANE_<NOM>_<VARIABLE>=…`
(`OTO_RUNNER_LANE_ANTHROPIC_OTO_WORKER_SECRET`, `OTO_RUNNER_LANE_OPENROUTER_OTO_RUNNER_MODEL`).
Il est POSÉ autour de la réservation et du travail de la voie, puis retiré : les providers
lisent leur environnement à l'appel, et un processus ne tient qu'un travail à la fois (le
provider a besoin du fil principal), donc rien d'une voie n'est visible depuis une autre.
Une variable propre à une famille (`PAR_VOIE`) posée hors voie est REFUSÉE au démarrage :
elle vaudrait pour toutes les voies sans que personne l'ait voulu.

La boucle : à chaque tour, les voies sont essayées dans l'ordre à partir du CURSEUR, une
réservation (le claim existant, inchangé) par voie ; la première qui rend un travail le
joue, et le curseur passe à la voie SUIVANTE — une famille qui a toujours du travail ne
prive jamais les autres de leur tour. Si aucune voie n'a de travail, le processus respire.

Les plafonds :
- une voie SANDBOX (abonnement, ferme : `RESERVE_SA_PLACE`) ne réserve QUE si elle tient
  déjà une place de la box (`POST /api/places`, borne `FERME_RUNS_MAX`) : jamais un travail
  pris puis mis en attente. Elle attend sa place au plus `OTO_RUNNER_POOL_PLACE_WAIT_S`
  (2 s) : une box pleine ne bloque pas les autres voies, la voie passe son tour ;
- une voie peut porter un plafond (`anthropic:2`) : au plus 2 travaux de cette famille à
  la fois sur la machine, tous processus du pool confondus (verrous `flock` dans
  `OTO_RUNNER_POOL_DIR`). Un processus ne tenant qu'un travail, le plafond n'a de sens
  qu'à plusieurs instances du pool : c'est la borne des limites de débit d'un fournisseur ;
- un travail par abonnement prêté : inchangé, tenu par la réservation (backend) et par le
  verrou du sandbox (la ferme).

Une voie en panne (réservation refusée, ferme injoignable, réglage refusé au démarrage)
se met en RÉPIT et les autres continuent. Le travail d'une voie ne fait jamais tomber la
boucle : `worker._un_travail` conclut déjà tout échec de travail.
"""
from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import re
import signal
import time
from dataclasses import dataclass, field
from typing import Optional

from . import journal, recette, worker
from .backend import BackendError

logger = logging.getLogger("oto_runner")

ENV_VOIES = "OTO_RUNNER_LANES"
PREFIXE = "OTO_RUNNER_LANE_"
ENV_DOSSIER = "OTO_RUNNER_POOL_DIR"
DOSSIER_DEFAUT = "/run/oto-runner-pool"
ENV_ATTENTE_PLACE = "OTO_RUNNER_POOL_PLACE_WAIT_S"
ATTENTE_PLACE_DEFAUT_S = 2.0
#: Le répit d'une voie en panne double à chaque échec, sans dépasser ce plafond.
REPIT_MAX_S = 300

#: Ce qui est PROPRE à une famille : se pose par voie, jamais pour tout le processus.
PAR_VOIE = frozenset({
    "OTO_WORKER_SECRET", "OTO_RUNNER_PROVIDER", "OTO_RUNNER_MODEL",
    "OTO_RUNNER_OPENAI_BASE", "OTO_RUNNER_OPENAI_DEPOT", "OTO_RUNNER_OPENAI_API_KEY",
    "ANTHROPIC_API_KEY", "OTO_RUNNER_ORG_KEYS_ONLY", "OTO_RUNNER_METERS_USAGE",
    "OTO_RUNNER_SONDE_FORFAIT", "OTO_RUNNER_ORGS", "OTO_RUNNER_DEPOT", "OTO_FERME_TOKEN",
})

_NOM = re.compile(r"^[a-z][a-z0-9]{0,30}$")


def mode_voies() -> bool:
    return bool((os.environ.get(ENV_VOIES) or "").strip())


def lire_voies(brut: str) -> list:
    """`anthropic:2,openrouter` → `[("anthropic", 2), ("openrouter", None)]`. Une liste
    illisible arrête le processus : c'est le réglage du pool lui-même."""
    voies, vus = [], set()
    for morceau in (m.strip() for m in brut.split(",")):
        if not morceau:
            continue
        nom, _, plafond = morceau.partition(":")
        nom = nom.strip().lower()
        if not _NOM.match(nom):
            raise SystemExit(f"{ENV_VOIES} : nom de voie refusé `{nom}` (lettres minuscules "
                             "et chiffres, sans tiret ni souligné)")
        if nom in vus:
            raise SystemExit(f"{ENV_VOIES} : la voie `{nom}` est nommée deux fois")
        vus.add(nom)
        if plafond.strip():
            try:
                n = int(plafond)
            except ValueError:
                n = 0
            if n < 1:
                raise SystemExit(f"{ENV_VOIES} : plafond refusé pour `{nom}` ({plafond!r}) : "
                                 "un entier ≥ 1 est attendu")
            voies.append((nom, n))
        else:
            voies.append((nom, None))
    if not voies:
        raise SystemExit(f"{ENV_VOIES} ne nomme aucune voie")
    return voies


def _env_de(nom: str, environ) -> dict:
    prefixe = f"{PREFIXE}{nom.upper()}_"
    return {k[len(prefixe):]: v for k, v in environ.items()
            if k.startswith(prefixe) and len(k) > len(prefixe)}


@dataclass
class Voie:
    nom: str
    plafond: Optional[int]
    env: dict
    portee: frozenset = frozenset()
    provider: object = None
    backend: object = None
    reglages: dict = field(default_factory=dict)
    sandbox: bool = False
    repit_jusqu_a: float = 0.0
    echecs: int = 0

    @contextlib.contextmanager
    def environnement(self):
        """L'environnement de CETTE voie, le temps du bloc : chaque clé de la portée est
        retirée, puis celles de la voie posées ; tout est rendu à la sortie."""
        avant = {k: os.environ.get(k) for k in self.portee}
        try:
            for k in self.portee:
                os.environ.pop(k, None)
            os.environ.update(self.env)
            yield
        finally:
            for k, v in avant.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def preparer(environ=None) -> list:
    """Les voies DÉCLARÉES, lues et vérifiées — pas encore montées."""
    environ = os.environ if environ is None else environ
    declarees = lire_voies(environ.get(ENV_VOIES) or "")
    globales = sorted(k for k in PAR_VOIE if (environ.get(k) or "").strip())
    if globales:
        raise SystemExit(
            f"{ENV_VOIES} est posé, et {', '.join(globales)} aussi, pour tout le processus : "
            "ces réglages sont propres à une famille. Pose-les par voie "
            f"({PREFIXE}<NOM>_<VARIABLE>), sinon une voie tournerait avec le secret ou les "
            "réglages d'une autre.")
    noms = {n for n, _ in declarees}
    orphelines = sorted({k for k in environ if k.startswith(PREFIXE)
                         and not any(k.startswith(f"{PREFIXE}{n.upper()}_") for n in noms)})
    if orphelines:
        logger.warning("variables de voie sans voie déclarée dans %s, ignorées : %s",
                       ENV_VOIES, ", ".join(orphelines))
    voies = [Voie(nom=n, plafond=p, env=_env_de(n, environ)) for n, p in declarees]
    portee = frozenset(PAR_VOIE.union(*(v.env.keys() for v in voies)))
    for v in voies:
        v.portee = portee
    return voies


def monter(v: Voie) -> None:
    """Le démarrage d'un worker d'une famille, dans l'environnement de SA voie : secret,
    provider, dépôt, clé, et les réglages de sa réservation — les mêmes que `worker.main`
    calcule pour un worker seul. Lève (SystemExit compris) si la voie ne peut pas servir."""
    if not (v.env.get("OTO_WORKER_SECRET") or "").strip():
        raise SystemExit(f"{PREFIXE}{v.nom.upper()}_OTO_WORKER_SECRET absent : chaque voie a "
                         "son propre secret de machine, jamais celui d'une autre")
    with v.environnement():
        if recette.mode_recette():
            raise SystemExit("la voie des recettes n'est pas servie par le pool : garde "
                             "l'unité oto-runner-recette")
        v.backend = worker.Backend(token=worker._secret_du_worker())
        provider = v.provider = worker.get_provider()
        depot = worker._depot_au_demarrage(provider)
        worker._verifier_cle_au_demarrage(provider, depot)
        one_shot = getattr(provider, "ONE_SHOT", False)
        mesure = worker._mesure_par_appel() and not one_shot
        sonde = worker._sonde_du_forfait() and getattr(provider, "VERIFIE_LE_FORFAIT", False)
        orgs = worker._orgs_servies()
        engine = getattr(provider, "ENGINE", "")
        # Exactement les mots-clés de `worker.main`, posés aux mêmes conditions.
        v.reglages = {"lease_seconds": 960 if one_shot else worker._LEASE_S, "depot": depot,
                      **({"org_key_only": True} if worker._cles_clients_seules() else {}),
                      **({"org_ids": orgs} if orgs else {}),
                      **({"engine": engine} if engine else {}),
                      **({"meters_usage": True} if mesure else {}),
                      **({"forfait_sonde": True} if sonde else {})}
        v.sandbox = bool(getattr(provider, "RESERVE_SA_PLACE", False))
        if v.plafond:
            os.makedirs(_dossier(), exist_ok=True)
        logger.info("voie %s armée — provider %s · modèle %s · clé %s · %s%s",
                    v.nom, getattr(provider, "__name__", "?").rsplit("_", 1)[-1],
                    worker._modele_courant(provider), worker._dire_la_cle(depot),
                    "place de la box avant chaque réservation" if v.sandbox
                    else "boucle", f" · plafond {v.plafond}" if v.plafond else "")


def _dossier() -> str:
    return (os.environ.get(ENV_DOSSIER) or "").strip() or DOSSIER_DEFAUT


def _attente_place() -> float:
    brut = (os.environ.get(ENV_ATTENTE_PLACE) or "").strip()
    try:
        return max(0.0, float(brut)) if brut else ATTENTE_PLACE_DEFAUT_S
    except ValueError:
        return ATTENTE_PLACE_DEFAUT_S


def prendre_creneau(v: Voie):
    """Un créneau de la voie, partagé par tous les processus du pool sur la machine.
    → None (pas de plafond), un descripteur verrouillé, ou False (plafond atteint)."""
    if not v.plafond:
        return None
    for i in range(v.plafond):
        fd = os.open(os.path.join(_dossier(), f"{v.nom}.{i}.lock"),
                     os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            os.close(fd)
    return False


def rendre_creneau(fd) -> None:
    if fd is None or fd is False:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _repit(v: Voie, cause, doubler: bool = True) -> None:
    """`doubler=False` : un claim refusé (backend redémarré, 502) se redemande au rythme
    d'un worker seul, sinon tout le pool resterait muet longtemps après le retour du backend."""
    v.echecs += 1
    delai = (min(worker._POLL_S * 2 ** (v.echecs - 1), REPIT_MAX_S) if doubler
             else worker._POLL_S)
    v.repit_jusqu_a = time.monotonic() + delai
    logger.warning("voie %s en répit %.0f s (échec %d) — les autres voies continuent : %s",
                   v.nom, delai, v.echecs, cause)


def _place(v: Voie) -> Optional[str]:
    """Une place de la box pour une voie sandbox, attendue brièvement. None = pas de
    place : la voie ne réserve pas, elle passe son tour."""
    p = v.provider
    try:
        place = p.reserver_place(attente_s=_attente_place())
    except p.PlacesNonServies as e:
        # ⚠️ Pas de repli « réserver sans place » ici, contrairement au worker seul :
        # dans un pool, c'est la place qui borne la mémoire de la box.
        _repit(v, f"la ferme ne sert pas la file des places, la voie ne prend rien : {e}")
        return None
    except Exception as e:  # noqa: BLE001 — ferme injoignable ou refus : répit, sans travail
        _repit(v, f"place : {e}")
        return None
    if place is None:
        logger.info("voie %s : ferme pleine — aucune place, la voie passe son tour", v.nom)
    return place


def essayer(v: Voie) -> bool:
    """Un tour de la voie : créneau, place, UNE réservation, et le travail s'il en vient
    un. → True si un travail a été pris."""
    if v.repit_jusqu_a > time.monotonic():
        return False
    try:
        with v.environnement():
            creneau = prendre_creneau(v)
            if creneau is False:
                return False
            place = None
            try:
                if v.sandbox:
                    place = _place(v)
                    if place is None:
                        return False
                    v.provider.tenir_place(place)
                try:
                    job = v.backend.claim(**v.reglages)
                except BackendError as e:
                    _repit(v, f"claim : {e}", doubler=False)
                    return False
                v.echecs = 0
                if not job:
                    return False
                if worker._arret_demande:
                    logger.info("arrêt demandé pendant la réservation — job %s (voie %s) "
                                "rendu à la file sans être entamé", job.get("id"), v.nom)
                    return True
                logger.info("voie %s : job %s", v.nom, job.get("id"))
                worker._un_travail(v.backend, job, v.provider)
                return True
            finally:
                if place:
                    v.provider.lacher_place()
                rendre_creneau(creneau)
    except Exception as e:  # noqa: BLE001 — une voie en panne n'arrête pas les autres
        _repit(v, f"{type(e).__name__} : {e}")
        return False


def tourner(voies: list) -> None:
    """La rotation : la première voie qui a du travail le joue, le curseur passe à la
    suivante ; un tour sans travail respire."""
    curseur = 0
    while not worker._arret_demande:
        pris = False
        for k in range(len(voies)):
            if worker._arret_demande:
                break
            i = (curseur + k) % len(voies)
            if essayer(voies[i]):
                curseur, pris = (i + 1) % len(voies), True
                break
        if not pris and not worker._arret_demande:
            time.sleep(worker._attente_a_vide())


def boucle() -> None:
    """Le worker à voies (`OTO_RUNNER_LANES`), appelé par `worker.main`."""
    voies = preparer()
    passages = journal.preparer()
    montees = []
    for v in voies:
        try:
            monter(v)
            montees.append(v)
        except (SystemExit, Exception) as e:  # noqa: BLE001 — une voie, pas le pool
            logger.error("voie %s HORS SERVICE jusqu'au redémarrage : %s", v.nom, e)
    if not montees:
        raise SystemExit("aucune voie n'a pu démarrer : voir les lignes « HORS SERVICE »")
    logger.info("pool armé — voies %s · journaux dans %s",
                ", ".join(f"{v.nom}:{v.plafond}" if v.plafond else v.nom for v in montees),
                passages)
    signal.signal(signal.SIGTERM, worker._demander_arret)
    signal.signal(signal.SIGINT, worker._demander_arret)
    tourner(montees)
    logger.info("pool sorti proprement — aucun travail interrompu")
