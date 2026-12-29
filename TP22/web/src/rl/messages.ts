import type { Configuration } from './configuration'
import type { Statistique } from './entrainement'

// Par défaut, le worker joue un pas à la fois à `vitesse` pas/s (mode pas à pas).
// `maximum` passe en mode rapide : pleine vitesse, sans cadence ni animation.
export type Rythme = {
  vitesse: number
  maximum: boolean
}

export type CommandeWorker =
  | { type: 'appliquer'; configuration: Configuration }
  | { type: 'nouveauLabyrinthe'; configuration: Configuration }
  | { type: 'definirEnCours'; enCours: boolean }
  | { type: 'rythme'; rythme: Rythme }

// Si `complet`, `nouveaux` contient tout l'historique (initialisation ou réinitialisation).
export type Instantane = {
  configuration: Configuration
  passages: Uint8Array
  q: Float64Array
  episodes: number
  epsilon: number
  enCours: boolean
  dernierChemin: number[]
  // Position de l'agent et chemin de l'épisode en cours (utiles en mode pas à pas).
  agent: number
  cheminEnCours: number[]
  nouveaux: Statistique[]
  complet: boolean
}
