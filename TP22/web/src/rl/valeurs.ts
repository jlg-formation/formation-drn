import { NB_ACTIONS } from './labyrinthe'

export function meilleureAction(q: Float64Array, cellule: number): number {
  let choix = 0
  for (let action = 1; action < NB_ACTIONS; action++) {
    if (q[cellule * NB_ACTIONS + action] > q[cellule * NB_ACTIONS + choix]) choix = action
  }
  return choix
}

// V(s) = max sur les quatre directions de Q(s, a), murs compris : un mur est une action qui laisse l'agent sur place.
export function valeurEtat(q: Float64Array, cellule: number): number {
  return q[cellule * NB_ACTIONS + meilleureAction(q, cellule)]
}
