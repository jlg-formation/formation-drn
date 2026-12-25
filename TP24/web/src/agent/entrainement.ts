import { Breakout } from '../game/breakout'
import { AgentDQN, HYPERPARAMETRES, epsilonPour } from './dqn'

export type Statistiques = {
  episodes: number
  pas: number
  epsilon: number
  meilleurScore: number
  scoreMoyen: number
  scores: number[]
  perte: number | null
}

const SCORES_POUR_MOYENNE = 20
const SCORES_CONSERVES = 200
const INTERVALLE_AFFICHAGE_MS = 100
const INTERVALLE_STATISTIQUES_MS = 1000
/** Durée de calcul avant de rendre la main au navigateur : assez long pour aller vite, assez court pour rester fluide. */
const TRANCHE_CALCUL_MS = 12

const statistiquesInitiales = (): Statistiques => ({
  episodes: 0,
  pas: 0,
  epsilon: HYPERPARAMETRES.epsilonDepart,
  meilleurScore: 0,
  scoreMoyen: 0,
  scores: [],
  perte: null,
})

/**
 * Boucle d'entraînement DQN à pleine vitesse : elle enchaîne les pas de jeu
 * pendant `TRANCHE_CALCUL_MS`, puis rend la main au navigateur pour que l'interface reste fluide.
 */
export class Entrainement {
  readonly partie = new Breakout()
  /** Si faux, la partie n'est plus redessinée et les statistiques sont envoyées moins souvent. */
  afficherPartie = false
  private readonly agent: AgentDQN
  private readonly rappel: (stats: Statistiques, partie: Breakout) => void
  private stats: Statistiques = statistiquesInitiales()
  private observation: Float32Array
  private enCours = false
  private arretDemande = false
  private dernierAffichage = 0

  constructor(agent: AgentDQN, rappel: (stats: Statistiques, partie: Breakout) => void) {
    this.agent = agent
    this.rappel = rappel
    this.observation = this.partie.observation()
  }

  /** Lance (ou reprend) la boucle d'entraînement. */
  async lancer(): Promise<void> {
    if (this.enCours) {
      this.arretDemande = false
      return
    }
    this.enCours = true
    this.arretDemande = false
    try {
      while (!this.arretDemande) {
        const fin = performance.now() + TRANCHE_CALCUL_MS
        do {
          await this.pas()
        } while (!this.arretDemande && performance.now() < fin)
        this.afficher(false)
        await new Promise((resolve) => setTimeout(resolve, 0))
      }
    } finally {
      this.enCours = false
      this.afficher(true)
    }
  }

  arreter(): void {
    this.arretDemande = true
  }

  private async pas(): Promise<void> {
    const epsilon = epsilonPour(this.stats.pas)
    const action = this.agent.choisirAction(this.observation, epsilon)
    const { recompense, termine } = this.partie.jouer(action)
    const suivante = this.partie.observation()
    this.agent.memoire.ajouter(this.observation, action, recompense, suivante, termine)

    this.stats.pas++
    this.stats.epsilon = epsilon
    if (termine) {
      this.enregistrerEpisode(this.partie.briquesDetruites)
      this.partie.reinitialiser()
      this.observation = this.partie.observation()
    } else {
      this.observation = suivante
    }

    if (this.stats.pas % HYPERPARAMETRES.frequenceApprentissage === 0) {
      const perte = await this.agent.apprendre()
      if (perte !== null) this.stats.perte = perte
    }
    if (this.stats.pas % HYPERPARAMETRES.frequenceCible === 0) {
      this.agent.synchroniserCible()
    }
  }

  private enregistrerEpisode(score: number): void {
    this.stats.episodes++
    this.stats.meilleurScore = Math.max(this.stats.meilleurScore, score)
    this.stats.scores = [...this.stats.scores, score].slice(-SCORES_CONSERVES)
    const recents = this.stats.scores.slice(-SCORES_POUR_MOYENNE)
    this.stats.scoreMoyen = recents.reduce((somme, valeur) => somme + valeur, 0) / recents.length
  }

  private afficher(force: boolean): void {
    const maintenant = performance.now()
    const intervalle = this.afficherPartie ? INTERVALLE_AFFICHAGE_MS : INTERVALLE_STATISTIQUES_MS
    if (!force && maintenant - this.dernierAffichage < intervalle) return
    this.dernierAffichage = maintenant
    this.rappel({ ...this.stats, scores: [...this.stats.scores] }, this.partie)
  }
}
