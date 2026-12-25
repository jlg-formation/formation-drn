import * as tf from '@tensorflow/tfjs'
import { NB_ACTIONS, TAILLE_OBSERVATION } from '../game/breakout'

export const HYPERPARAMETRES = {
  gamma: 0.99,
  tauxApprentissage: 1e-3,
  capacite: 50_000,
  tailleLot: 64,
  neurones: 128,
  debutApprentissage: 1_000,
  frequenceApprentissage: 4,
  frequenceCible: 1_000,
  epsilonDepart: 1,
  epsilonFin: 0.05,
  pasDecroissanceEpsilon: 30_000,
} as const

const CLE_SAUVEGARDE = 'indexeddb://tp24-breakout-dqn'

/** Probabilité d'explorer (action aléatoire) : décroît linéairement de epsilonDepart à epsilonFin. */
export function epsilonPour(pas: number): number {
  const { epsilonDepart, epsilonFin, pasDecroissanceEpsilon } = HYPERPARAMETRES
  const fraction = Math.min(1, pas / pasDecroissanceEpsilon)
  return epsilonDepart + (epsilonFin - epsilonDepart) * fraction
}

export type LotExperience = {
  etats: Float32Array
  actions: Int32Array
  recompenses: Float32Array
  etatsSuivants: Float32Array
  fins: Float32Array
}

/** Mémoire de rejeu circulaire : stocke les transitions (s, a, r, s', fin). */
export class MemoireRejeu {
  taille = 0
  private position = 0
  private readonly capacite: number
  private readonly etats: Float32Array
  private readonly etatsSuivants: Float32Array
  private readonly actions: Int32Array
  private readonly recompenses: Float32Array
  private readonly fins: Float32Array

  constructor(capacite: number) {
    this.capacite = capacite
    this.etats = new Float32Array(capacite * TAILLE_OBSERVATION)
    this.etatsSuivants = new Float32Array(capacite * TAILLE_OBSERVATION)
    this.actions = new Int32Array(capacite)
    this.recompenses = new Float32Array(capacite)
    this.fins = new Float32Array(capacite)
  }

  ajouter(etat: Float32Array, action: number, recompense: number, suivant: Float32Array, fin: boolean): void {
    const i = this.position
    this.etats.set(etat, i * TAILLE_OBSERVATION)
    this.etatsSuivants.set(suivant, i * TAILLE_OBSERVATION)
    this.actions[i] = action
    this.recompenses[i] = recompense
    this.fins[i] = fin ? 1 : 0
    this.position = (i + 1) % this.capacite
    this.taille = Math.min(this.taille + 1, this.capacite)
  }

  echantillon(n: number): LotExperience {
    const lot: LotExperience = {
      etats: new Float32Array(n * TAILLE_OBSERVATION),
      actions: new Int32Array(n),
      recompenses: new Float32Array(n),
      etatsSuivants: new Float32Array(n * TAILLE_OBSERVATION),
      fins: new Float32Array(n),
    }
    for (let k = 0; k < n; k++) {
      const i = Math.floor(Math.random() * this.taille)
      const debut = i * TAILLE_OBSERVATION
      const destination = k * TAILLE_OBSERVATION
      lot.etats.set(this.etats.subarray(debut, debut + TAILLE_OBSERVATION), destination)
      lot.etatsSuivants.set(this.etatsSuivants.subarray(debut, debut + TAILLE_OBSERVATION), destination)
      lot.actions[k] = this.actions[i]
      lot.recompenses[k] = this.recompenses[i]
      lot.fins[k] = this.fins[i]
    }
    return lot
  }
}

function creerReseau(): tf.LayersModel {
  const reseau = tf.sequential({
    layers: [
      tf.layers.dense({ units: HYPERPARAMETRES.neurones, activation: 'relu', inputShape: [TAILLE_OBSERVATION] }),
      tf.layers.dense({ units: HYPERPARAMETRES.neurones, activation: 'relu' }),
      tf.layers.dense({ units: NB_ACTIONS }),
    ],
  })
  reseau.compile({
    optimizer: tf.train.adam(HYPERPARAMETRES.tauxApprentissage),
    loss: (yVrai, yPredit) => tf.losses.huberLoss(yVrai, yPredit),
  })
  return reseau
}

/**
 * Agent DQN : un réseau en ligne qui apprend, et un réseau cible figé
 * (resynchronisé périodiquement) qui fournit les valeurs de Bellman.
 */
export class AgentDQN {
  reseau: tf.LayersModel
  memoire: MemoireRejeu
  private cible: tf.LayersModel

  constructor() {
    this.reseau = creerReseau()
    this.cible = creerReseau()
    this.synchroniserCible()
    this.memoire = new MemoireRejeu(HYPERPARAMETRES.capacite)
  }

  choisirAction(observation: Float32Array, epsilon: number): number {
    if (Math.random() < epsilon) return Math.floor(Math.random() * NB_ACTIONS)
    return this.actionGloutonne(observation)
  }

  actionGloutonne(observation: Float32Array): number {
    return tf.tidy(() => {
      const q = this.reseau.predict(tf.tensor2d(observation, [1, TAILLE_OBSERVATION])) as tf.Tensor
      return q.argMax(1).dataSync()[0]
    })
  }

  /** Une étape de descente de gradient sur un lot tiré de la mémoire. Renvoie la perte, ou null si trop peu de données. */
  async apprendre(): Promise<number | null> {
    if (this.memoire.taille < HYPERPARAMETRES.debutApprentissage) return null
    const lot = this.memoire.echantillon(HYPERPARAMETRES.tailleLot)
    const n = lot.actions.length

    // Cible de Bellman y = r + gamma * max_a' Q_cible(s', a') * (1 - fin), appliquée à la seule action jouée.
    const [entrees, cibles] = tf.tidy((): [tf.Tensor2D, tf.Tensor2D] => {
      const etats = tf.tensor2d(lot.etats, [n, TAILLE_OBSERVATION])
      const suivants = tf.tensor2d(lot.etatsSuivants, [n, TAILLE_OBSERVATION])
      const actions = tf.oneHot(tf.tensor1d(lot.actions, 'int32'), NB_ACTIONS).toFloat()
      const recompenses = tf.tensor1d(lot.recompenses)
      const nonFins = tf.scalar(1).sub(tf.tensor1d(lot.fins))

      const meilleureSuivante = (this.cible.predict(suivants) as tf.Tensor2D).max(1)
      const valeurCible = recompenses.add(meilleureSuivante.mul(nonFins).mul(HYPERPARAMETRES.gamma))

      const qActuelle = this.reseau.predict(etats) as tf.Tensor2D
      const cibles = qActuelle
        .mul(tf.scalar(1).sub(actions))
        .add(actions.mul(valeurCible.expandDims(1))) as tf.Tensor2D
      return [etats, cibles]
    })

    const perte = await this.reseau.trainOnBatch(entrees, cibles)
    entrees.dispose()
    cibles.dispose()
    return Array.isArray(perte) ? perte[0] : perte
  }

  synchroniserCible(): void {
    this.cible.setWeights(this.reseau.getWeights())
  }

  /** Remplace les poids du réseau en ligne (par exemple après un chargement) et le réseau cible. */
  chargerPoids(modele: tf.LayersModel): void {
    this.reseau.setWeights(modele.getWeights())
    modele.dispose()
    this.synchroniserCible()
  }

  async sauvegarder(): Promise<void> {
    await this.reseau.save(CLE_SAUVEGARDE)
  }

  static async chargerSauvegarde(): Promise<tf.LayersModel | null> {
    try {
      return await tf.loadLayersModel(CLE_SAUVEGARDE)
    } catch {
      return null
    }
  }

  dispose(): void {
    this.reseau.dispose()
    this.cible.dispose()
  }
}
