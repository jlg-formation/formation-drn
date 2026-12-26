"""Casse-briques pour l'entraînement Python.

Copie fidèle du moteur du site (TP24/web/src/game/breakout.ts) : un modèle entraîné ici
doit voir exactement le même monde et les mêmes observations que dans le navigateur.
Toute modification du moteur web doit être reportée ici.
"""

import math
import random

import numpy as np

LARGEUR = 480
HAUTEUR = 360
RAYON_BALLE = 6
VITESSE_BALLE = 5
LARGEUR_RAQUETTE = 80
HAUTEUR_RAQUETTE = 10
LIGNES = 5
COLONNES = 8
LARGEUR_BRIQUE = 48
HAUTEUR_BRIQUE = 16
MAX_PAS = 8000
# L'agent choisit une action puis la garde pendant ce nombre de pas de jeu.
REPETITION_ACTION = 4

NB_ACTIONS = 3
TAILLE_OBSERVATION = 5 + LIGNES * COLONNES

NB_BRIQUES = LIGNES * COLONNES
ESPACEMENT_BRIQUE = 4
X_BRIQUES = (LARGEUR - (COLONNES * (LARGEUR_BRIQUE + ESPACEMENT_BRIQUE) - ESPACEMENT_BRIQUE)) / 2
Y_BRIQUES = 40
Y_RAQUETTE = HAUTEUR - 24
VITESSE_RAQUETTE = 7
ANGLE_MAX_RAQUETTE = math.pi / 3
Y_BALLE_DEPART = Y_BRIQUES + LIGNES * (HAUTEUR_BRIQUE + ESPACEMENT_BRIQUE) + 40

RECOMPENSE_BRIQUE = 1
RECOMPENSE_PERTE_BALLE = -1
RECOMPENSE_VICTOIRE = 5


def borner(valeur, minimum, maximum):
    return min(maximum, max(minimum, valeur))


def rectangle_brique(index):
    ligne, colonne = divmod(index, COLONNES)
    return (
        X_BRIQUES + colonne * (LARGEUR_BRIQUE + ESPACEMENT_BRIQUE),
        Y_BRIQUES + ligne * (HAUTEUR_BRIQUE + ESPACEMENT_BRIQUE),
    )


class Breakout:
    def __init__(self, generateur=None):
        self.generateur = generateur or random.Random()
        self.reinitialiser()

    def reinitialiser(self):
        angle = (self.generateur.random() * 2 - 1) * (math.pi / 4)
        self.raquette = (LARGEUR - LARGEUR_RAQUETTE) / 2
        self.balle_x = LARGEUR / 2
        self.balle_y = Y_BALLE_DEPART
        self.vitesse_x = VITESSE_BALLE * math.sin(angle)
        self.vitesse_y = VITESSE_BALLE * math.cos(angle)
        self.briques = [1] * NB_BRIQUES
        self.pas = 0
        self.briques_detruites = 0
        self.termine = False
        # Vrai si la partie est coupée par MAX_PAS : ce n'est ni une défaite ni une victoire.
        self.tronquee = False

    def jouer(self, action):
        """Action : 0 = gauche, 1 = immobile, 2 = droite. Renvoie (récompense, terminé)."""
        if self.termine:
            raise RuntimeError("Partie terminée : appelez reinitialiser() avant de jouer.")

        direction = -1 if action == 0 else 1 if action == 2 else 0
        self.raquette = borner(self.raquette + direction * VITESSE_RAQUETTE, 0, LARGEUR - LARGEUR_RAQUETTE)

        y_precedent = self.balle_y
        self.balle_x += self.vitesse_x
        self.balle_y += self.vitesse_y
        self._rebondir_sur_murs()

        recompense = self._toucher_brique(y_precedent)
        self._rebondir_sur_raquette()
        self.pas += 1

        if self.balle_y - RAYON_BALLE > HAUTEUR:
            recompense += RECOMPENSE_PERTE_BALLE
            self.termine = True
        elif self.briques_detruites == NB_BRIQUES:
            recompense += RECOMPENSE_VICTOIRE
            self.termine = True
        elif self.pas >= MAX_PAS:
            self.termine = True
            self.tronquee = True
        return recompense, self.termine

    def observation(self):
        obs = np.zeros(TAILLE_OBSERVATION, dtype=np.float32)
        obs[0] = self.raquette / (LARGEUR - LARGEUR_RAQUETTE)
        obs[1] = self.balle_x / LARGEUR
        obs[2] = self.balle_y / HAUTEUR
        obs[3] = self.vitesse_x / VITESSE_BALLE
        obs[4] = self.vitesse_y / VITESSE_BALLE
        obs[5:] = self.briques
        return obs

    def _rebondir_sur_murs(self):
        if self.balle_x - RAYON_BALLE < 0:
            self.balle_x = RAYON_BALLE
            self.vitesse_x = -self.vitesse_x
        elif self.balle_x + RAYON_BALLE > LARGEUR:
            self.balle_x = LARGEUR - RAYON_BALLE
            self.vitesse_x = -self.vitesse_x
        if self.balle_y - RAYON_BALLE < 0:
            self.balle_y = RAYON_BALLE
            self.vitesse_y = -self.vitesse_y

    def _rebondir_sur_raquette(self):
        bas_balle = self.balle_y + RAYON_BALLE
        touche = (
            self.vitesse_y > 0
            and Y_RAQUETTE <= bas_balle <= Y_RAQUETTE + HAUTEUR_RAQUETTE + VITESSE_BALLE
            and self.raquette - RAYON_BALLE <= self.balle_x <= self.raquette + LARGEUR_RAQUETTE + RAYON_BALLE
        )
        if not touche:
            return

        centre = self.raquette + LARGEUR_RAQUETTE / 2
        decalage = borner((self.balle_x - centre) / (LARGEUR_RAQUETTE / 2), -1, 1)
        angle = decalage * ANGLE_MAX_RAQUETTE
        self.vitesse_x = VITESSE_BALLE * math.sin(angle)
        self.vitesse_y = -VITESSE_BALLE * math.cos(angle)
        self.balle_y = Y_RAQUETTE - RAYON_BALLE

    def _toucher_brique(self, y_precedent):
        for index in range(NB_BRIQUES):
            if self.briques[index] == 0:
                continue
            x, y = rectangle_brique(index)
            proche_x = borner(self.balle_x, x, x + LARGEUR_BRIQUE)
            proche_y = borner(self.balle_y, y, y + HAUTEUR_BRIQUE)
            dx = self.balle_x - proche_x
            dy = self.balle_y - proche_y
            if dx * dx + dy * dy > RAYON_BALLE * RAYON_BALLE:
                continue

            self.briques[index] = 0
            self.briques_detruites += 1
            dessus_ou_dessous = y_precedent + RAYON_BALLE <= y or y_precedent - RAYON_BALLE >= y + HAUTEUR_BRIQUE
            if dessus_ou_dessous:
                self.vitesse_y = -self.vitesse_y
            else:
                self.vitesse_x = -self.vitesse_x
            return RECOMPENSE_BRIQUE
        return 0
