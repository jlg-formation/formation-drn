import type { Rng } from './rng'

export const NB_ACTIONS = 4

export const ACTIONS = [
  { nom: 'haut', ligne: -1, colonne: 0 },
  { nom: 'droite', ligne: 0, colonne: 1 },
  { nom: 'bas', ligne: 1, colonne: 0 },
  { nom: 'gauche', ligne: 0, colonne: -1 },
] as const

// passages[cellule * 4 + action] = 1 si le mur de ce côté est ouvert, 0 sinon.
export type Labyrinthe = { taille: number; passages: Uint8Array }

export function deplacer(taille: number, cellule: number, action: number): number {
  const ligne = Math.floor(cellule / taille) + ACTIONS[action].ligne
  const colonne = (cellule % taille) + ACTIONS[action].colonne
  return ligne * taille + colonne
}

// Backtracker récursif (itératif) : labyrinthe parfait, donc toujours résoluble.
export function genererLabyrinthe(taille: number, rng: Rng): Labyrinthe {
  const passages = new Uint8Array(taille * taille * NB_ACTIONS)
  const visitee = new Uint8Array(taille * taille)
  const pile = [0]
  visitee[0] = 1

  while (pile.length > 0) {
    const cellule = pile[pile.length - 1]
    const ligne = Math.floor(cellule / taille)
    const colonne = cellule % taille
    const possibles: number[] = []
    for (let action = 0; action < NB_ACTIONS; action++) {
      const l = ligne + ACTIONS[action].ligne
      const c = colonne + ACTIONS[action].colonne
      if (l >= 0 && l < taille && c >= 0 && c < taille && visitee[l * taille + c] === 0) {
        possibles.push(action)
      }
    }
    if (possibles.length === 0) {
      pile.pop()
      continue
    }
    const action = possibles[rng.entier(possibles.length)]
    const suivante = deplacer(taille, cellule, action)
    passages[cellule * NB_ACTIONS + action] = 1
    passages[suivante * NB_ACTIONS + ((action + 2) % NB_ACTIONS)] = 1
    visitee[suivante] = 1
    pile.push(suivante)
  }

  return { taille, passages }
}
