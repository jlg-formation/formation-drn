"""Entraîne un agent DQN (PyTorch) sur le casse-briques et exporte le modèle en ONNX.

Le fichier ONNX produit (TP24/models/breakout-dqn.onnx) est servi au site web par
TP24/web/vite.config.ts. L'export est écrit d'abord dans un fichier temporaire
puis renommé, pour que le site ne lise jamais un fichier à moitié écrit.
Seul le meilleur modèle de l'entraînement, évalué sans hasard, est exporté.

L'entraînement se fait sur CPU : pour un réseau aussi petit, les allers-retours avec
le GPU coûtent plus cher que le calcul lui-même.
"""

import argparse
import collections
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from torch import nn

from breakout import (
    HAUTEUR,
    LARGEUR,
    LARGEUR_RAQUETTE,
    NB_ACTIONS,
    NB_BRIQUES,
    RAYON_BALLE,
    REPETITION_ACTION,
    TAILLE_OBSERVATION,
    VITESSE_BALLE,
    VITESSE_RAQUETTE,
    Y_RAQUETTE,
    Breakout,
)

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = RACINE / "TP24" / "models"
CHECKPOINT = DOSSIER_MODELES / "breakout-dqn.pt"
ONNX = DOSSIER_MODELES / "breakout-dqn.onnx"
SEED = 42

TAILLE_CACHE = 50_000
TAILLE_LOT = 64
DEBUT_APPRENTISSAGE = 1_000
# Récompenses réelles additionnées avant de s'appuyer sur la valeur estimée (en décisions).
RETOUR_N_PAS = 3
# Part du réseau entraîné mélangée au réseau cible à chaque apprentissage.
MELANGE_CIBLE = 0.005
NORME_MAX_GRADIENT = 10.0
GAMMA = 0.99
TAUX_APPRENTISSAGE = 2.5e-4
TAUX_APPRENTISSAGE_FIN = 2.5e-5
EPSILON_DEBUT = 1.0
EPSILON_FIN = 0.05
PAS_DECROISSANCE_EPSILON = 100_000
PAS_LOG_STATS = 10_000
PARTIES_EVALUATION = 30
GRAINE_EVALUATION = 10_000

logger = logging.getLogger("tp24.train")


def configurer_logs() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# Nombre de repères que reperes_raquette ajoute à l'observation.
NB_REPERES = 4
# Demi-largeur de la zone où la raquette renvoie la balle.
DEMI_PORTEE_RAQUETTE = LARGEUR_RAQUETTE / 2 + RAYON_BALLE
# Durée (en pas) qui vaut 1 dans le repère « temps restant ».
DUREE_REFERENCE = 60.0
# Durée prise par convention tant que la balle monte : rien ne presse.
DUREE_BALLE_MONTANTE = 120.0


def reperes_raquette(obs: torch.Tensor) -> torch.Tensor:
    """Repères pour se placer : deux écarts horizontaux, le temps restant et l'urgence.

    - écarts raquette-balle et raquette-point de chute, en largeurs de raquette ;
    - temps restant avant que la balle arrive à la hauteur de la raquette ;
    - urgence : distance à parcourir jusqu'au point de chute, rapportée à ce que la raquette
      peut encore couvrir. Au-delà de 1 en valeur absolue, la balle est hors d'atteinte.

    Calculés dans le réseau à partir de l'observation : l'entrée du modèle ONNX ne change pas.
    Le point de chute tient compte des rebonds sur les murs, mais ignore les briques.
    """
    centre = obs[:, 0] * (LARGEUR - LARGEUR_RAQUETTE) + LARGEUR_RAQUETTE / 2
    x = obs[:, 1] * LARGEUR
    y = obs[:, 2] * HAUTEUR
    vitesse_x = obs[:, 3] * VITESSE_BALLE
    vitesse_y = obs[:, 4] * VITESSE_BALLE

    # Le minimum évite une division par zéro ; en jeu, |vitesse_y| vaut toujours au moins 2,5.
    duree = (Y_RAQUETTE - RAYON_BALLE - y).clamp(min=0) / vitesse_y.clamp(min=1.0)
    # Les rebonds « déplient » la trajectoire : on la replie entre les deux murs.
    largeur_utile = LARGEUR - 2 * RAYON_BALLE
    depliee = x + vitesse_x * duree - RAYON_BALLE
    reste = depliee - 2 * largeur_utile * torch.floor(depliee / (2 * largeur_utile))
    chute = RAYON_BALLE + largeur_utile - (reste - largeur_utile).abs()
    descend = vitesse_y > 0
    chute = torch.where(descend, chute, x)
    duree = torch.where(descend, duree, torch.full_like(duree, DUREE_BALLE_MONTANTE))
    temps = (duree / DUREE_REFERENCE).clamp(max=2.0)
    urgence = ((chute - centre) / (VITESSE_RAQUETTE * duree + DEMI_PORTEE_RAQUETTE)).clamp(-2.0, 2.0)
    return torch.stack(
        [(x - centre) / LARGEUR_RAQUETTE, (chute - centre) / LARGEUR_RAQUETTE, temps, urgence],
        dim=1,
    )


class Reseau(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.couches = nn.Sequential(
            nn.Linear(TAILLE_OBSERVATION + NB_REPERES, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, NB_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.couches(torch.cat([x, reperes_raquette(x)], dim=1))


class Memoire:
    def __init__(self, taille: int) -> None:
        self.taille = taille
        self.obs = np.zeros((taille, TAILLE_OBSERVATION), dtype=np.float32)
        self.suivantes = np.zeros((taille, TAILLE_OBSERVATION), dtype=np.float32)
        self.actions = np.zeros(taille, dtype=np.int64)
        self.recompenses = np.zeros(taille, dtype=np.float32)
        # Poids de la valeur future : GAMMA**n, ou 0 si la partie s'est vraiment terminée.
        self.escomptes = np.zeros(taille, dtype=np.float32)
        self.position = 0
        self.remplie = 0

    def ajouter(self, obs, action, recompense, suivante, escompte) -> None:
        i = self.position
        self.obs[i] = obs
        self.actions[i] = action
        self.recompenses[i] = recompense
        self.suivantes[i] = suivante
        self.escomptes[i] = escompte
        self.position = (i + 1) % self.taille
        self.remplie = min(self.remplie + 1, self.taille)

    def etat(self) -> dict:
        return {
            "obs": self.obs,
            "suivantes": self.suivantes,
            "actions": self.actions,
            "recompenses": self.recompenses,
            "escomptes": self.escomptes,
            "position": self.position,
            "remplie": self.remplie,
        }

    def charger(self, etat: dict) -> None:
        self.obs[:] = etat["obs"]
        self.suivantes[:] = etat["suivantes"]
        self.actions[:] = etat["actions"]
        self.recompenses[:] = etat["recompenses"]
        self.escomptes[:] = etat["escomptes"]
        self.position = etat["position"]
        self.remplie = etat["remplie"]

    def echantillonner(self, generateur: np.random.Generator, taille: int):
        idx = generateur.integers(0, self.remplie, size=taille)
        return (
            self.obs[idx],
            self.actions[idx],
            self.recompenses[idx],
            self.suivantes[idx],
            self.escomptes[idx],
        )


def epsilon_a(pas: int) -> float:
    fraction = min(1.0, pas / PAS_DECROISSANCE_EPSILON)
    return EPSILON_DEBUT + (EPSILON_FIN - EPSILON_DEBUT) * fraction


def taux_apprentissage_a(pas: int, pas_total: int) -> float:
    fraction = min(1.0, pas / pas_total)
    return TAUX_APPRENTISSAGE + (TAUX_APPRENTISSAGE_FIN - TAUX_APPRENTISSAGE) * fraction


def jouer_decision(jeu: Breakout, action: int) -> tuple[int, bool]:
    """Garde la même action pendant REPETITION_ACTION pas (moins si la partie se termine)."""
    total = 0
    for _ in range(REPETITION_ACTION):
        recompense, termine = jeu.jouer(action)
        total += recompense
        if termine:
            break
    return total, jeu.termine


def memoriser_plus_ancienne(memoire: Memoire, attente: collections.deque, suivante, terminee: bool) -> None:
    """Range la plus ancienne décision en attente, avec le cumul des récompenses qui l'ont suivie."""
    cumul = sum(GAMMA**i * recompense for i, (_, _, recompense) in enumerate(attente))
    escompte = 0.0 if terminee else GAMMA ** len(attente)
    obs, action, _ = attente.popleft()
    memoire.ajouter(obs, action, cumul, suivante, escompte)


def evaluer(reseau: Reseau) -> dict:
    """Joue sans hasard, toujours sur les mêmes parties, pour comparer les modèles entre eux."""
    parties = [Breakout(random.Random(GRAINE_EVALUATION + i)) for i in range(PARTIES_EVALUATION)]
    en_cours = parties
    recompenses = 0
    while en_cours:
        obs = torch.from_numpy(np.stack([jeu.observation() for jeu in en_cours]))
        with torch.no_grad():
            actions = reseau(obs).argmax(dim=1).tolist()
        for jeu, action in zip(en_cours, actions):
            recompenses += jouer_decision(jeu, action)[0]
        en_cours = [jeu for jeu in en_cours if not jeu.termine]
    return {
        "score": recompenses / len(parties),
        "briques": float(np.mean([jeu.briques_detruites for jeu in parties])),
        "victoires": float(np.mean([jeu.briques_detruites == NB_BRIQUES for jeu in parties])),
        "pas": float(np.mean([jeu.pas for jeu in parties])),
    }


def est_meilleur(resultat: dict, meilleur: dict | None) -> bool:
    """Meilleur score moyen (briques, bonus de victoire, balle perdue) ; à égalité, parties plus courtes."""
    if meilleur is None:
        return True
    return (resultat["score"], -resultat["pas"]) > (meilleur["score"], -meilleur["pas"])


def sauver_checkpoint(reseau, cible, optimiseur, memoire: Memoire, progression: dict) -> None:
    """Sauvegarde tout l'état pour pouvoir reprendre l'entraînement (écriture atomique)."""
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    temporaire = CHECKPOINT.with_suffix(".pt.tmp")
    torch.save(
        {
            "reseau": reseau.state_dict(),
            "cible": cible.state_dict(),
            "optimiseur": optimiseur.state_dict(),
            "memoire": memoire.etat(),
            "progression": progression,
        },
        temporaire,
    )
    os.replace(temporaire, CHECKPOINT)


def charger_checkpoint(reseau, cible, optimiseur, memoire: Memoire) -> dict:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Aucun checkpoint à reprendre : {CHECKPOINT}")
    donnees = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    entrees_reseau = donnees["reseau"]["couches.0.weight"].shape[1]
    if "escomptes" not in donnees["memoire"] or entrees_reseau != TAILLE_OBSERVATION + NB_REPERES:
        raise RuntimeError(
            f"Checkpoint d'une ancienne version du TP, impossible à reprendre : {CHECKPOINT}. "
            "Relancez l'entraînement depuis zéro (mise run tp24:train)."
        )
    reseau.load_state_dict(donnees["reseau"])
    cible.load_state_dict(donnees["cible"])
    optimiseur.load_state_dict(donnees["optimiseur"])
    memoire.charger(donnees["memoire"])
    logger.info("Checkpoint repris : %s", CHECKPOINT)
    return donnees["progression"]


def exporter_onnx(reseau: Reseau, chemin: Path) -> None:
    """Exporte le réseau en ONNX (entrée 'observation', sortie 'q') et vérifie l'export."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".onnx.tmp")
    exemple = torch.zeros((1, TAILLE_OBSERVATION), dtype=torch.float32)
    torch.onnx.export(
        reseau,
        (exemple,),
        str(temporaire),
        input_names=["observation"],
        output_names=["q"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
    )
    # Ré-enregistrer pour fusionner les éventuelles données externes dans un seul fichier.
    modele = onnx.load(str(temporaire))
    onnx.save(modele, str(temporaire))
    # L'export dynamo écrit les poids dans un fichier .data séparé ; après fusion il n'est plus utile.
    temporaire.with_name(temporaire.name + ".data").unlink(missing_ok=True)
    onnx.checker.check_model(str(temporaire))

    # Vérification : PyTorch et ONNX doivent donner les mêmes Q-valeurs.
    obs = np.random.default_rng(SEED).uniform(-1, 1, size=(4, TAILLE_OBSERVATION)).astype(np.float32)
    q_onnx = ReferenceEvaluator(str(temporaire)).run("q", {"observation": obs})[0]
    with torch.no_grad():
        q_torch = reseau(torch.from_numpy(obs)).numpy()
    ecart = float(np.abs(q_onnx - q_torch).max())
    if ecart > 1e-4:
        raise RuntimeError(f"Export ONNX incohérent avec PyTorch (écart max {ecart}).")

    os.replace(temporaire, chemin)
    logger.info("Modèle ONNX exporté : %s (écart PyTorch/ONNX %.2e)", chemin, ecart)


def apprendre(reseau, cible, optimiseur, perte_fn, lot) -> None:
    o, a, r, s, e = (torch.from_numpy(tableau) for tableau in lot)
    with torch.no_grad():
        # Double DQN : le réseau en ligne choisit l'action, la cible l'évalue.
        a_suivante = reseau(s).argmax(dim=1, keepdim=True)
        cible_q = r + e * cible(s).gather(1, a_suivante).squeeze(1)
    q_pris = reseau(o).gather(1, a.unsqueeze(1)).squeeze(1)
    perte = perte_fn(q_pris, cible_q)
    optimiseur.zero_grad()
    perte.backward()
    nn.utils.clip_grad_norm_(reseau.parameters(), NORME_MAX_GRADIENT)
    optimiseur.step()
    with torch.no_grad():
        for p_cible, p in zip(cible.parameters(), reseau.parameters()):
            p_cible.lerp_(p, MELANGE_CIBLE)


def entrainer(pas_total: int, intervalle_export: int, reprendre: bool) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    generateur = np.random.default_rng(SEED)
    logger.info("Entraînement sur CPU, cible %d pas", pas_total)

    jeu = Breakout(random.Random(SEED))
    reseau = Reseau()
    cible = Reseau()
    cible.load_state_dict(reseau.state_dict())
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=TAUX_APPRENTISSAGE)
    perte_fn = nn.SmoothL1Loss()
    memoire = Memoire(TAILLE_CACHE)

    pas = 0
    episodes = 0
    meilleur: dict | None = None
    scores_recents: collections.deque[int] = collections.deque(maxlen=50)
    briques_recentes: collections.deque[int] = collections.deque(maxlen=50)
    if reprendre:
        progression = charger_checkpoint(reseau, cible, optimiseur, memoire)
        pas = progression["pas"]
        episodes = progression["episodes"]
        meilleur = progression["meilleur"]
        scores_recents.extend(progression["scores_recents"])
        briques_recentes.extend(progression["briques_recentes"])
        if pas >= pas_total:
            logger.info("Déjà à %d pas, rien à faire (augmentez --pas pour continuer).", pas)
            return

    obs = jeu.observation()
    score_episode = 0
    # Dernières décisions (obs, action, récompense), en attente de leurs RETOUR_N_PAS récompenses.
    attente: collections.deque = collections.deque()

    while pas < pas_total:
        if random.random() < epsilon_a(pas):
            action = random.randrange(NB_ACTIONS)
        else:
            with torch.no_grad():
                q = reseau(torch.from_numpy(obs).unsqueeze(0))
            action = int(q.argmax(dim=1).item())

        pas_avant, pas_partie = pas, jeu.pas
        recompense, termine = jouer_decision(jeu, action)
        pas += jeu.pas - pas_partie
        suivante = jeu.observation()
        score_episode += recompense

        # Une partie coupée par la limite de temps n'est pas une vraie fin : l'avenir garde sa valeur.
        fin_reelle = termine and not jeu.tronquee
        attente.append((obs, action, recompense))
        if len(attente) == RETOUR_N_PAS:
            memoriser_plus_ancienne(memoire, attente, suivante, fin_reelle)

        if termine:
            while attente:
                memoriser_plus_ancienne(memoire, attente, suivante, fin_reelle)
            episodes += 1
            scores_recents.append(score_episode)
            briques_recentes.append(jeu.briques_detruites)
            score_episode = 0
            jeu.reinitialiser()
            obs = jeu.observation()
        else:
            obs = suivante

        if memoire.remplie >= DEBUT_APPRENTISSAGE:
            for groupe in optimiseur.param_groups:
                groupe["lr"] = taux_apprentissage_a(pas, pas_total)
            apprendre(reseau, cible, optimiseur, perte_fn, memoire.echantillonner(generateur, TAILLE_LOT))

        # Une décision avance de plusieurs pas : on teste le franchissement d'un multiple.
        if pas // PAS_LOG_STATS > pas_avant // PAS_LOG_STATS and scores_recents:
            logger.info(
                "pas %d | épisodes %d | score moyen %.2f | briques moyennes %.2f | epsilon %.3f",
                pas,
                episodes,
                np.mean(scores_recents),
                np.mean(briques_recentes),
                epsilon_a(pas),
            )

        if pas // intervalle_export > pas_avant // intervalle_export or pas >= pas_total:
            meilleur = evaluer_et_exporter(reseau, pas, meilleur)
            progression = {
                "pas": pas,
                "episodes": episodes,
                "meilleur": meilleur,
                "scores_recents": list(scores_recents),
                "briques_recentes": list(briques_recentes),
            }
            sauver_checkpoint(reseau, cible, optimiseur, memoire, progression)
            logger.info("Checkpoint sauvegardé : %s (pas %d)", CHECKPOINT, pas)

    logger.info(
        "Meilleur modèle : score %.1f, %.1f briques en moyenne, au pas %d",
        meilleur["score"],
        meilleur["briques"],
        meilleur["pas_entrainement"],
    )


def evaluer_et_exporter(reseau: Reseau, pas: int, meilleur: dict | None) -> dict:
    """Évalue le réseau et l'exporte pour le web s'il bat le meilleur. Renvoie le meilleur résultat."""
    resultat = evaluer(reseau)
    logger.info(
        "évaluation au pas %d | score %.1f | briques %.1f/%d | victoires %.0f %% | durée moyenne %.0f pas",
        pas,
        resultat["score"],
        resultat["briques"],
        NB_BRIQUES,
        100 * resultat["victoires"],
        resultat["pas"],
    )
    if not est_meilleur(resultat, meilleur):
        logger.info("Pas d'export : le modèle du pas %d reste le meilleur.", meilleur["pas_entrainement"])
        return meilleur
    exporter_onnx(reseau, ONNX)
    return {**resultat, "pas_entrainement": pas}


def analyser_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraîne le DQN du casse-briques et exporte en ONNX.")
    parser.add_argument("--pas", type=int, default=500_000, help="Nombre de pas de jeu d'entraînement.")
    parser.add_argument(
        "--intervalle-export",
        type=int,
        default=50_000,
        help="Tous les N pas : évaluer, exporter le modèle ONNX s'il est le meilleur, sauver le checkpoint.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reprendre depuis TP24/models/breakout-dqn.pt (--pas est alors le total visé).",
    )
    return parser.parse_args()


def main() -> None:
    configurer_logs()
    args = analyser_arguments()
    entrainer(args.pas, args.intervalle_export, args.resume)


if __name__ == "__main__":
    main()
