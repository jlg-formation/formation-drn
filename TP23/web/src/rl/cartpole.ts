// Physique du CartPole, identique à celle de Gymnasium (CartPole-v1) : mêmes constantes, même pas d'Euler.

export const NB_ACTIONS = 2 // 0 = pousser à gauche, 1 = pousser à droite
export const LIMITE_X = 2.4
export const LIMITE_THETA = 12 * (Math.PI / 180)
export const LONGUEUR_MAX = 500
export const PAS_TEMPS = 0.02
export const DEMI_LONGUEUR_BALAI = 0.5

const GRAVITE = 9.8
const MASSE_CHARIOT = 1.0
const MASSE_BALAI = 0.1
const MASSE_TOTALE = MASSE_CHARIOT + MASSE_BALAI
const LONGUEUR_MASSE_BALAI = MASSE_BALAI * DEMI_LONGUEUR_BALAI
export const FORCE = 10

export function forceAction(action: number): number {
  return action === 1 ? FORCE : -FORCE
}

export type EtatChariot = {
  x: number
  vitesse: number
  theta: number
  vitesseAngulaire: number
}

export type Pas = {
  etat: EtatChariot
  termine: boolean
}

export function initialiser(uniforme: () => number): EtatChariot {
  return {
    x: uniforme() * 0.1 - 0.05,
    vitesse: uniforme() * 0.1 - 0.05,
    theta: uniforme() * 0.1 - 0.05,
    vitesseAngulaire: uniforme() * 0.1 - 0.05,
  }
}

export function pasChariot(etat: EtatChariot, force: number): Pas {
  const cos = Math.cos(etat.theta)
  const sin = Math.sin(etat.theta)
  const temp = (force + LONGUEUR_MASSE_BALAI * etat.vitesseAngulaire ** 2 * sin) / MASSE_TOTALE
  const accAngulaire =
    (GRAVITE * sin - cos * temp) / (DEMI_LONGUEUR_BALAI * (4 / 3 - (MASSE_BALAI * cos ** 2) / MASSE_TOTALE))
  const accX = temp - (LONGUEUR_MASSE_BALAI * accAngulaire * cos) / MASSE_TOTALE

  const suivant: EtatChariot = {
    x: etat.x + PAS_TEMPS * etat.vitesse,
    vitesse: etat.vitesse + PAS_TEMPS * accX,
    theta: etat.theta + PAS_TEMPS * etat.vitesseAngulaire,
    vitesseAngulaire: etat.vitesseAngulaire + PAS_TEMPS * accAngulaire,
  }
  const termine = Math.abs(suivant.x) > LIMITE_X || Math.abs(suivant.theta) > LIMITE_THETA
  return { etat: suivant, termine }
}
