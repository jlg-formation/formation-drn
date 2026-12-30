import * as tf from '@tensorflow/tfjs'
import { forceAction, initialiser, LONGUEUR_MAX, NB_ACTIONS, pasChariot, type EtatChariot } from './cartpole'
import { Rng } from './rng'

export const HYPERPARAMETRES = {
  gamma: 0.99,
  tauxApprentissage: 1e-3,
  taillePaquet: 64,
  capaciteTampon: 20000,
  debutApprentissage: 500,
  epsilonDebut: 1,
  epsilonFin: 0.05,
  epsilonDuree: 5000,
}

const DIMENSION_ETAT = 4
// Un apprentissage (mise à jour des poids) toutes les N étapes, pour limiter le calcul sur le CPU.
const FREQUENCE_APPRENTISSAGE = 4

// Les deux réseaux partagent la même graine d'initialisation : au départ, ils sont identiques.
export function construireReseau(graine: number): tf.Sequential {
  const initialiseur = () => tf.initializers.glorotUniform({ seed: graine })
  return tf.sequential({
    layers: [
      tf.layers.dense({ units: 64, activation: 'relu', inputShape: [DIMENSION_ETAT], kernelInitializer: initialiseur() }),
      tf.layers.dense({ units: 64, activation: 'relu', kernelInitializer: initialiseur() }),
      tf.layers.dense({ units: NB_ACTIONS, kernelInitializer: initialiseur() }),
    ],
  })
}

// Copie les poids du réseau source vers la cible. Les tenseurs renvoyés par getWeights() sont ceux
// du réseau source : on ne les libère pas, seules les copies temporaires sont libérées.
function recopierPoids(source: tf.Sequential, destination: tf.Sequential): void {
  const copies = source.getWeights().map((p) => p.clone())
  destination.setWeights(copies)
  copies.forEach((p) => p.dispose())
}

function versVecteur(etat: EtatChariot): number[] {
  return [etat.x, etat.vitesse, etat.theta, etat.vitesseAngulaire]
}

class Tampon {
  readonly capacite: number
  private readonly etats: Float32Array
  private readonly suivants: Float32Array
  private readonly actions: Int32Array
  private readonly recompenses: Float32Array
  private readonly fins: Float32Array
  private position = 0
  taille = 0

  constructor(capacite: number) {
    this.capacite = capacite
    this.etats = new Float32Array(capacite * DIMENSION_ETAT)
    this.suivants = new Float32Array(capacite * DIMENSION_ETAT)
    this.actions = new Int32Array(capacite)
    this.recompenses = new Float32Array(capacite)
    this.fins = new Float32Array(capacite)
  }

  ajouter(etat: EtatChariot, action: number, recompense: number, suivant: EtatChariot, fin: boolean): void {
    const i = this.position
    this.etats.set(versVecteur(etat), i * DIMENSION_ETAT)
    this.suivants.set(versVecteur(suivant), i * DIMENSION_ETAT)
    this.actions[i] = action
    this.recompenses[i] = recompense
    this.fins[i] = fin ? 1 : 0
    this.position = (i + 1) % this.capacite
    this.taille = Math.min(this.taille + 1, this.capacite)
  }

  lot(indices: number[]) {
    const n = indices.length
    const etats = new Float32Array(n * DIMENSION_ETAT)
    const suivants = new Float32Array(n * DIMENSION_ETAT)
    const actions = new Int32Array(n)
    const recompenses = new Float32Array(n)
    const fins = new Float32Array(n)
    indices.forEach((j, k) => {
      etats.set(this.etats.subarray(j * DIMENSION_ETAT, (j + 1) * DIMENSION_ETAT), k * DIMENSION_ETAT)
      suivants.set(this.suivants.subarray(j * DIMENSION_ETAT, (j + 1) * DIMENSION_ETAT), k * DIMENSION_ETAT)
      actions[k] = this.actions[j]
      recompenses[k] = this.recompenses[j]
      fins[k] = this.fins[j]
    })
    return { etats, suivants, actions, recompenses, fins }
  }
}

export type Evenement = { episodeTermine?: number }

// Un agent DQN. Avec `avecCible`, deux réseaux : le réseau en ligne apprend, le réseau cible
// (copie figée, recopiée tous les `frequenceCible` pas) fournit les valeurs de référence.
// Sans cible, un seul réseau sert à la fois à agir et à calculer sa propre référence.
export class AgentDqn {
  readonly enLigne: tf.Sequential
  readonly cible: tf.Sequential | undefined
  private readonly optimiseur = tf.train.adam(HYPERPARAMETRES.tauxApprentissage)
  private readonly tampon = new Tampon(HYPERPARAMETRES.capaciteTampon)
  private readonly rng: Rng
  private readonly frequenceCible: number
  private env: EtatChariot
  longueur = 0
  episode = 0
  pas = 0
  dernierePerte = 0
  action = 0

  constructor(graine: number, avecCible: boolean, frequenceCible: number) {
    this.rng = new Rng(graine)
    this.frequenceCible = frequenceCible
    this.enLigne = construireReseau(graine)
    if (avecCible) {
      this.cible = construireReseau(graine)
      recopierPoids(this.enLigne, this.cible)
    }
    this.env = initialiser(() => this.rng.suivant())
  }

  get epsilon(): number {
    const { epsilonDebut, epsilonFin, epsilonDuree } = HYPERPARAMETRES
    return Math.max(epsilonFin, epsilonDebut - ((epsilonDebut - epsilonFin) * this.pas) / epsilonDuree)
  }

  get etat(): EtatChariot {
    return this.env
  }

  q(etat: EtatChariot): [number, number] {
    const entree = tf.tensor2d([versVecteur(etat)])
    const sortie = this.enLigne.predict(entree) as tf.Tensor
    const valeurs = sortie.dataSync()
    entree.dispose()
    sortie.dispose()
    return [valeurs[0], valeurs[1]]
  }

  private choisirAction(etat: EtatChariot): number {
    if (this.rng.suivant() < this.epsilon) return this.rng.entier(NB_ACTIONS)
    const [gauche, droite] = this.q(etat)
    return droite > gauche ? 1 : 0
  }

  etape(): Evenement {
    const action = this.choisirAction(this.env)
    this.action = action
    const { etat: suivant, termine } = pasChariot(this.env, forceAction(action))
    this.tampon.ajouter(this.env, action, 1, suivant, termine)
    this.env = suivant
    this.longueur++
    this.pas++

    const evenement: Evenement = {}
    if (termine || this.longueur >= LONGUEUR_MAX) {
      evenement.episodeTermine = this.longueur
      this.episode++
      this.longueur = 0
      this.env = initialiser(() => this.rng.suivant())
    }

    if (this.tampon.taille >= HYPERPARAMETRES.debutApprentissage && this.pas % FREQUENCE_APPRENTISSAGE === 0) {
      this.apprendre()
    }
    if (this.cible && this.pas % this.frequenceCible === 0) recopierPoids(this.enLigne, this.cible)
    return evenement
  }

  private apprendre(): void {
    const n = HYPERPARAMETRES.taillePaquet
    const indices = Array.from({ length: n }, () => this.rng.entier(this.tampon.taille))
    const lot = this.tampon.lot(indices)
    const reseauReference = this.cible ?? this.enLigne

    const perte = tf.tidy(() => {
      const etats = tf.tensor2d(lot.etats, [n, DIMENSION_ETAT])
      const suivants = tf.tensor2d(lot.suivants, [n, DIMENSION_ETAT])
      const recompenses = tf.tensor1d(lot.recompenses)
      const fins = tf.tensor1d(lot.fins)
      const masque = tf.oneHot(tf.tensor1d(lot.actions, 'int32'), NB_ACTIONS)

      const meilleurSuivant = (reseauReference.predict(suivants) as tf.Tensor).max(1)
      const cibleValeur = recompenses.add(
        meilleurSuivant.mul(HYPERPARAMETRES.gamma).mul(tf.scalar(1).sub(fins)),
      )

      return this.optimiseur.minimize(() => {
        const predit = (this.enLigne.predict(etats) as tf.Tensor).mul(masque).sum(1)
        return tf.losses.meanSquaredError(cibleValeur, predit)
      }, true) as tf.Scalar
    })

    if (this.pas % 100 === 0) this.dernierePerte = perte.dataSync()[0]
    perte.dispose()
  }
}
