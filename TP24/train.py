"""Entraîne un agent DQN (PyTorch) sur le casse-briques et exporte le modèle en ONNX.

Le fichier ONNX produit (TP24/models/breakout-dqn.onnx) est servi au site web par
TP24/web/vite.config.ts. L'export est écrit d'abord dans un fichier temporaire
puis renommé, pour que le site ne lise jamais un fichier à moitié écrit.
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

from breakout import NB_ACTIONS, TAILLE_OBSERVATION, Breakout

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_MODELES = RACINE / "TP24" / "models"
CHECKPOINT = DOSSIER_MODELES / "breakout-dqn.pt"
ONNX = DOSSIER_MODELES / "breakout-dqn.onnx"
SEED = 42

TAILLE_CACHE = 50_000
TAILLE_LOT = 64
DEBUT_APPRENTISSAGE = 1_000
APPRENDRE_TOUS_LES = 4
SYNCHRO_CIBLE_TOUS_LES = 1_000
GAMMA = 0.99
TAUX_APPRENTISSAGE = 2.5e-4
EPSILON_DEBUT = 1.0
EPSILON_FIN = 0.05
PAS_DECROISSANCE_EPSILON = 100_000
PAS_LOG_STATS = 10_000

logger = logging.getLogger("tp24.train")


def configurer_logs() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class Reseau(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.couches = nn.Sequential(
            nn.Linear(TAILLE_OBSERVATION, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, NB_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.couches(x)


class Memoire:
    def __init__(self, taille: int) -> None:
        self.taille = taille
        self.obs = np.zeros((taille, TAILLE_OBSERVATION), dtype=np.float32)
        self.suivantes = np.zeros((taille, TAILLE_OBSERVATION), dtype=np.float32)
        self.actions = np.zeros(taille, dtype=np.int64)
        self.recompenses = np.zeros(taille, dtype=np.float32)
        self.terminees = np.zeros(taille, dtype=np.float32)
        self.position = 0
        self.remplie = 0

    def ajouter(self, obs, action, recompense, suivante, terminee) -> None:
        i = self.position
        self.obs[i] = obs
        self.actions[i] = action
        self.recompenses[i] = recompense
        self.suivantes[i] = suivante
        self.terminees[i] = float(terminee)
        self.position = (i + 1) % self.taille
        self.remplie = min(self.remplie + 1, self.taille)

    def etat(self) -> dict:
        return {
            "obs": self.obs,
            "suivantes": self.suivantes,
            "actions": self.actions,
            "recompenses": self.recompenses,
            "terminees": self.terminees,
            "position": self.position,
            "remplie": self.remplie,
        }

    def charger(self, etat: dict) -> None:
        self.obs[:] = etat["obs"]
        self.suivantes[:] = etat["suivantes"]
        self.actions[:] = etat["actions"]
        self.recompenses[:] = etat["recompenses"]
        self.terminees[:] = etat["terminees"]
        self.position = etat["position"]
        self.remplie = etat["remplie"]

    def echantillonner(self, generateur: np.random.Generator, taille: int):
        idx = generateur.integers(0, self.remplie, size=taille)
        return (
            self.obs[idx],
            self.actions[idx],
            self.recompenses[idx],
            self.suivantes[idx],
            self.terminees[idx],
        )


def epsilon_a(pas: int) -> float:
    fraction = min(1.0, pas / PAS_DECROISSANCE_EPSILON)
    return EPSILON_DEBUT + (EPSILON_FIN - EPSILON_DEBUT) * fraction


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


def charger_checkpoint(reseau, cible, optimiseur, memoire: Memoire, device: torch.device) -> dict:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Aucun checkpoint à reprendre : {CHECKPOINT}")
    donnees = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    reseau.load_state_dict(donnees["reseau"])
    cible.load_state_dict(donnees["cible"])
    optimiseur.load_state_dict(donnees["optimiseur"])
    memoire.charger(donnees["memoire"])
    logger.info("Checkpoint repris : %s", CHECKPOINT)
    return donnees["progression"]


def exporter_onnx(reseau: Reseau, chemin: Path, device: torch.device) -> None:
    """Exporte le réseau en ONNX (entrée 'observation', sortie 'q') et vérifie l'export."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".onnx.tmp")
    reseau_cpu = Reseau().to("cpu")
    reseau_cpu.load_state_dict({k: v.detach().cpu() for k, v in reseau.state_dict().items()})
    reseau_cpu.eval()

    exemple = torch.zeros((1, TAILLE_OBSERVATION), dtype=torch.float32)
    torch.onnx.export(
        reseau_cpu,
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
        q_torch = reseau_cpu(torch.from_numpy(obs)).numpy()
    ecart = float(np.abs(q_onnx - q_torch).max())
    if ecart > 1e-4:
        raise RuntimeError(f"Export ONNX incohérent avec PyTorch (écart max {ecart}).")

    os.replace(temporaire, chemin)
    logger.info("Modèle ONNX exporté : %s (écart PyTorch/ONNX %.2e)", chemin, ecart)


def entrainer(pas_total: int, intervalle_export: int, reprendre: bool) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    generateur = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Entraînement sur %s, cible %d pas", device, pas_total)

    jeu = Breakout(random.Random(SEED))
    reseau = Reseau().to(device)
    cible = Reseau().to(device)
    cible.load_state_dict(reseau.state_dict())
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=TAUX_APPRENTISSAGE)
    perte_fn = nn.SmoothL1Loss()
    memoire = Memoire(TAILLE_CACHE)

    pas_depart = 0
    episodes = 0
    scores_recents: collections.deque[int] = collections.deque(maxlen=50)
    briques_recentes: collections.deque[int] = collections.deque(maxlen=50)
    if reprendre:
        progression = charger_checkpoint(reseau, cible, optimiseur, memoire, device)
        pas_depart = progression["pas"]
        episodes = progression["episodes"]
        scores_recents.extend(progression["scores_recents"])
        briques_recentes.extend(progression["briques_recentes"])
        if pas_depart >= pas_total:
            logger.info("Déjà à %d pas, rien à faire (augmentez --pas pour continuer).", pas_depart)
            return

    obs = jeu.observation()
    score_episode = 0

    for pas in range(pas_depart + 1, pas_total + 1):
        if random.random() < epsilon_a(pas):
            action = random.randrange(NB_ACTIONS)
        else:
            with torch.no_grad():
                q = reseau(torch.from_numpy(obs).to(device).unsqueeze(0))
            action = int(q.argmax(dim=1).item())

        recompense, termine = jeu.jouer(action)
        suivante = jeu.observation()
        memoire.ajouter(obs, action, recompense, suivante, termine)
        score_episode += recompense

        if termine:
            episodes += 1
            scores_recents.append(score_episode)
            briques_recentes.append(jeu.briques_detruites)
            score_episode = 0
            jeu.reinitialiser()
            obs = jeu.observation()
        else:
            obs = suivante

        if memoire.remplie >= DEBUT_APPRENTISSAGE and pas % APPRENDRE_TOUS_LES == 0:
            o, a, r, s, t = memoire.echantillonner(generateur, TAILLE_LOT)
            o_t = torch.from_numpy(o).to(device)
            a_t = torch.from_numpy(a).to(device)
            r_t = torch.from_numpy(r).to(device)
            s_t = torch.from_numpy(s).to(device)
            t_t = torch.from_numpy(t).to(device)
            with torch.no_grad():
                cible_q = r_t + GAMMA * (1 - t_t) * cible(s_t).max(dim=1).values
            q_pris = reseau(o_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
            perte = perte_fn(q_pris, cible_q)
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()

        if pas % SYNCHRO_CIBLE_TOUS_LES == 0:
            cible.load_state_dict(reseau.state_dict())

        if pas % PAS_LOG_STATS == 0 and scores_recents:
            logger.info(
                "pas %d | épisodes %d | score moyen %.2f | briques moyennes %.2f | epsilon %.3f",
                pas,
                episodes,
                np.mean(scores_recents),
                np.mean(briques_recentes),
                epsilon_a(pas),
            )

        if pas % intervalle_export == 0:
            sauvegarder(reseau, cible, optimiseur, memoire, pas, episodes, scores_recents, briques_recentes, device)

    sauvegarder(reseau, cible, optimiseur, memoire, pas_total, episodes, scores_recents, briques_recentes, device)


def sauvegarder(reseau, cible, optimiseur, memoire, pas, episodes, scores_recents, briques_recentes, device) -> None:
    """Exporte le modèle pour le web et sauvegarde le checkpoint pour la reprise."""
    exporter_onnx(reseau, ONNX, device)
    progression = {
        "pas": pas,
        "episodes": episodes,
        "scores_recents": list(scores_recents),
        "briques_recentes": list(briques_recentes),
    }
    sauver_checkpoint(reseau, cible, optimiseur, memoire, progression)
    logger.info("Checkpoint sauvegardé : %s (pas %d)", CHECKPOINT, pas)


def analyser_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraîne le DQN du casse-briques et exporte en ONNX.")
    parser.add_argument("--pas", type=int, default=500_000, help="Nombre de pas d'entraînement.")
    parser.add_argument(
        "--intervalle-export",
        type=int,
        default=50_000,
        help="Exporter le modèle ONNX et le checkpoint tous les N pas.",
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
