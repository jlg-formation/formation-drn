import { type Configuration } from './configuration'
import { deplacer, genererLabyrinthe, NB_ACTIONS, type Labyrinthe } from './labyrinthe'
import { Rng } from './rng'

// Au-delà, les plus anciens épisodes sont écartés (la courbe ne garde que les plus récents).
export const HISTORIQUE_MAX = 20000

export type Statistique = {
  episode: number
  pas: number
  retour: number
  succes: boolean
  epsilon: number
}

export type EtatSauvegarde = {
  configuration: Configuration
  q: Float64Array
  rngEtat: number
  episodes: number
  historique: Statistique[]
  enCours: boolean
}

export function meilleureAction(q: Float64Array, cellule: number): number {
  let choix = 0
  for (let action = 1; action < NB_ACTIONS; action++) {
    if (q[cellule * NB_ACTIONS + action] > q[cellule * NB_ACTIONS + choix]) choix = action
  }
  return choix
}

// Meilleure direction parmi les côtés ouverts : un mur n'est pas un choix.
export function meilleureActionOuverte(q: Float64Array, passages: Uint8Array, cellule: number): number {
  let choix = -1
  for (let action = 0; action < NB_ACTIONS; action++) {
    if (passages[cellule * NB_ACTIONS + action] !== 1) continue
    if (choix === -1 || q[cellule * NB_ACTIONS + action] > q[cellule * NB_ACTIONS + choix]) choix = action
  }
  return choix
}

// V(s) = max sur les directions ouvertes de Q(s, a).
export function valeurEtat(q: Float64Array, passages: Uint8Array, cellule: number): number {
  return q[cellule * NB_ACTIONS + meilleureActionOuverte(q, passages, cellule)]
}

// Chemin suivi par la politique gloutonne, depuis l'entrée. Il s'arrête à la sortie,
// sur un mur, ou après un nombre de pas qui exclut toute boucle infinie.
export function cheminGourmand(labyrinthe: Labyrinthe, q: Float64Array): number[] {
  const arrivee = labyrinthe.taille * labyrinthe.taille - 1
  const chemin = [0]
  let cellule = 0
  while (cellule !== arrivee && chemin.length <= labyrinthe.taille * labyrinthe.taille) {
    const action = meilleureAction(q, cellule)
    if (labyrinthe.passages[cellule * NB_ACTIONS + action] === 0) break
    cellule = deplacer(labyrinthe.taille, cellule, action)
    chemin.push(cellule)
  }
  return chemin
}

export class Entrainement {
  readonly configuration: Configuration
  readonly labyrinthe: Labyrinthe
  readonly q: Float64Array
  readonly rng: Rng
  episodes = 0
  enCours = true
  historique: Statistique[] = []
  dernierChemin: number[] = [0]

  // État de l'épisode en cours, pour le mode pas à pas.
  episodeEnCours = false
  cellule = 0
  pas = 0
  retour = 0
  succes = false
  chemin: number[] = [0]
  epsilonEpisode = 0

  constructor(configuration: Configuration, rngEtat?: number) {
    this.configuration = configuration
    // Le labyrinthe ne dépend que de la graine : il est recréé à l'identique au chargement.
    this.labyrinthe = genererLabyrinthe(configuration.taille, new Rng(configuration.seed))
    this.q = new Float64Array(configuration.taille * configuration.taille * NB_ACTIONS)
    this.rng = new Rng(rngEtat ?? configuration.seed)
  }

  static restaurer(etat: EtatSauvegarde): Entrainement {
    const entrainement = new Entrainement(etat.configuration, etat.rngEtat)
    entrainement.q.set(etat.q)
    entrainement.episodes = etat.episodes
    entrainement.historique = etat.historique
    entrainement.enCours = etat.enCours
    return entrainement
  }

  versEtat(): EtatSauvegarde {
    return {
      configuration: this.configuration,
      q: this.q.slice(),
      rngEtat: this.rng.etat,
      episodes: this.episodes,
      historique: this.historique,
      enCours: this.enCours,
    }
  }

  epsilon(): number {
    const c = this.configuration
    if (c.epsilonEpisodes <= 0) return c.epsilonFin
    const avancement = Math.min(1, this.episodes / c.epsilonEpisodes)
    return c.epsilonDebut + (c.epsilonFin - c.epsilonDebut) * avancement
  }

  private valeurMax(cellule: number): number {
    return valeurEtat(this.q, this.labyrinthe.passages, cellule)
  }

  // Les ex æquo sont départagés au hasard (échantillonnage par réservoir) avec le générateur de l'agent.
  private actionGloutonne(cellule: number): number {
    let meilleure = -Infinity
    let choix = 0
    let egalites = 0
    for (let action = 0; action < NB_ACTIONS; action++) {
      const valeur = this.q[cellule * NB_ACTIONS + action]
      if (valeur > meilleure) {
        meilleure = valeur
        choix = action
        egalites = 1
      } else if (valeur === meilleure) {
        egalites++
        if (this.rng.entier(egalites) === 0) choix = action
      }
    }
    return choix
  }

  // Un épisode est joué pas à pas : `pasEpisode` avance d'un pas et renvoie la statistique à la fin de l'épisode.
  private demarrerEpisode(): void {
    this.episodeEnCours = true
    this.cellule = 0
    this.retour = 0
    this.pas = 0
    this.succes = false
    this.chemin = [0]
    this.epsilonEpisode = this.epsilon()
  }

  pasEpisode(): Statistique | undefined {
    if (!this.episodeEnCours) this.demarrerEpisode()
    const c = this.configuration
    const arrivee = this.labyrinthe.taille * this.labyrinthe.taille - 1
    const epsilon = this.epsilonEpisode
    const cellule = this.cellule

    const action = this.rng.suivant() < epsilon ? this.rng.entier(NB_ACTIONS) : this.actionGloutonne(cellule)
    const indice = cellule * NB_ACTIONS + action
    const ouvert = this.labyrinthe.passages[indice] === 1
    this.pas++

    // Un mur ne déplace pas l'agent mais coûte une pénalité ; un pas réussi coûte la fatigue.
    let recompense = c.recompenses.mur
    let suivante = cellule
    let terminal = false
    if (ouvert) {
      suivante = deplacer(this.labyrinthe.taille, cellule, action)
      recompense = c.recompenses.pas
      if (suivante === arrivee) {
        recompense += c.recompenses.sortie
        terminal = true
      }
    }

    // Pas d'amorçage après la sortie : la valeur future d'un état terminal est nulle.
    const cible = recompense + (terminal ? 0 : c.gamma * this.valeurMax(suivante))
    this.q[indice] += c.alpha * (cible - this.q[indice])

    this.retour += recompense
    if (ouvert) this.chemin.push(suivante)
    this.cellule = suivante
    if (!terminal && this.pas < c.maxPas) return undefined

    this.succes = terminal
    this.episodeEnCours = false
    this.episodes++
    this.dernierChemin = this.chemin
    const statistique: Statistique = {
      episode: this.episodes,
      pas: this.pas,
      retour: this.retour,
      succes: this.succes,
      epsilon,
    }
    this.historique.push(statistique)
    if (this.historique.length > HISTORIQUE_MAX + 1000) {
      this.historique.splice(0, this.historique.length - HISTORIQUE_MAX)
    }
    return statistique
  }

  jouerEpisode(): Statistique {
    let statistique = this.pasEpisode()
    while (!statistique) statistique = this.pasEpisode()
    return statistique
  }
}
