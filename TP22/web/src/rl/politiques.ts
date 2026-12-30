import type { Configuration } from './configuration'
import { deplacer, NB_ACTIONS, type Labyrinthe } from './labyrinthe'
import { Rng } from './rng'
import { meilleureAction } from './valeurs'

export type Politique = 'aleatoire' | 'mainGauche' | 'prioriteAbsolue' | 'bellman'

export const POLITIQUES: { id: Politique; nom: string; description: string }[] = [
  { id: 'aleatoire', nom: 'Aléatoire', description: 'Chaque pas tire une direction au hasard. Pas d’apprentissage.' },
  { id: 'mainGauche', nom: 'Main gauche', description: 'Suit le mur de gauche. Politique fixe : les Q ne changent pas.' },
  { id: 'prioriteAbsolue', nom: 'Priorité absolue', description: 'Ouest, nord, est, sud. Politique fixe : les Q ne changent pas.' },
  { id: 'bellman', nom: 'Bellman (apprise)', description: 'Politique gloutonne sur les Q, avec ε-greedy. Les Q s’apprennent.' },
]

// Indices de ACTIONS : nord 0, est 1, sud 2, ouest 3.
// Priorité absolue : ouest, nord, est, sud, quelle que soit l'orientation.
const ORDRE_ABSOLU = [3, 0, 1, 2]
// Main gauche : l'agent commence orienté vers la droite.
export const ORIENTATION_INITIALE = 1

export type ResultatPolitique = {
  politique: Politique
  chemin: number[]
  pas: number
  retour: number
  succes: boolean
  // Vrai si une politique déterministe revient sur un état déjà vu : elle ne sortira jamais.
  boucle: boolean
}

// Premier côté ouvert dans l'ordre donné ; -1 si aucun (impossible dans un labyrinthe parfait).
function premierOuvert(passages: Uint8Array, cellule: number, ordre: readonly number[]): number {
  return ordre.find((action) => passages[cellule * NB_ACTIONS + action] === 1) ?? -1
}

// Action jouée depuis `cellule` ; `orientation` (dernière direction prise) ne sert qu'à la main gauche.
export function choisirAction(
  politique: Politique,
  labyrinthe: Labyrinthe,
  cellule: number,
  orientation: number,
  q: Float64Array,
  rng: Rng,
): number {
  const { passages } = labyrinthe
  if (politique === 'aleatoire') return rng.entier(NB_ACTIONS)
  if (politique === 'mainGauche') {
    // Relatif à l'orientation : gauche, tout droit, droite, demi-tour.
    return premierOuvert(passages, cellule, [
      (orientation + 3) % NB_ACTIONS,
      orientation,
      (orientation + 1) % NB_ACTIONS,
      (orientation + 2) % NB_ACTIONS,
    ])
  }
  if (politique === 'prioriteAbsolue') return premierOuvert(passages, cellule, ORDRE_ABSOLU)
  return meilleureAction(q, cellule)
}

// Joue un épisode complet avec une politique fixe, sans apprentissage, avec les récompenses de la configuration.
export function jouerPolitique(
  labyrinthe: Labyrinthe,
  configuration: Configuration,
  politique: Politique,
  q: Float64Array,
): ResultatPolitique {
  const { taille, passages } = labyrinthe
  const arrivee = taille * taille - 1
  const { recompenses } = configuration
  const rng = new Rng(configuration.seed)
  const dejaVus = new Set<number>()
  const chemin = [0]
  let cellule = 0
  let orientation = ORIENTATION_INITIALE
  let pas = 0
  let retour = 0
  let succes = false
  let boucle = false

  while (!succes && pas < configuration.maxPas) {
    // Politique déterministe : le même état donne toujours la même action, donc un état revu boucle à l'infini.
    if (politique !== 'aleatoire') {
      const etat = politique === 'mainGauche' ? cellule * NB_ACTIONS + orientation : cellule
      if (dejaVus.has(etat)) {
        boucle = true
        break
      }
      dejaVus.add(etat)
    }

    const action = choisirAction(politique, labyrinthe, cellule, orientation, q, rng)
    pas++
    if (passages[cellule * NB_ACTIONS + action] !== 1) {
      // Un mur ne déplace pas l'agent mais coûte une pénalité.
      retour += recompenses.mur
      continue
    }
    cellule = deplacer(taille, cellule, action)
    orientation = action
    chemin.push(cellule)
    retour += recompenses.pas
    if (cellule === arrivee) {
      retour += recompenses.sortie
      succes = true
    }
  }

  return { politique, chemin, pas, retour, succes, boucle }
}
