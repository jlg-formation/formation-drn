import * as tf from '@tensorflow/tfjs'
import { AgentDqn } from './agent'
import type { CommandeWorker, MessageWorker } from './messages'

// Un worker = un agent. Le navigateur ne ralentit pas un worker quand l'onglet est masqué.
type ContexteWorker = {
  postMessage: (message: MessageWorker) => void
  onmessage: ((evenement: MessageEvent<CommandeWorker>) => void) | null
}

const contexte = self as unknown as ContexteWorker

// Au-delà de 60 pas/s, on regroupe les pas dans un même cycle de 16 ms.
const CYCLE_MS = 16
const SEUIL_REGROUPEMENT = 60

let vitesse = 50
let enCours = true
let session = 0

const attendre = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

function publier(agent: AgentDqn): void {
  const { x, theta } = agent.etat
  contexte.postMessage({
    type: 'etat',
    x,
    theta,
    q: agent.q(agent.etat),
    action: agent.action,
    episode: agent.episode,
    pas: agent.pas,
    epsilon: agent.epsilon,
    dernierePerte: agent.dernierePerte,
    enCours,
  })
}

async function boucle(numeroSession: number, cible: boolean, graine: number, frequenceCible: number): Promise<void> {
  await tf.setBackend('cpu')
  await tf.ready()
  if (numeroSession !== session) return
  const agent = new AgentDqn(graine, cible, frequenceCible)

  while (numeroSession === session) {
    if (!enCours) {
      await attendre(100)
      continue
    }
    const regroupe = vitesse >= SEUIL_REGROUPEMENT
    const pasParCycle = regroupe ? Math.max(1, Math.round((vitesse * CYCLE_MS) / 1000)) : 1
    for (let i = 0; i < pasParCycle; i++) {
      const { episodeTermine } = agent.etape()
      if (episodeTermine !== undefined) {
        contexte.postMessage({ type: 'episode', episode: agent.episode, longueur: episodeTermine })
      }
    }
    publier(agent)
    await attendre(regroupe ? CYCLE_MS : 1000 / vitesse)
  }
  agent.enLigne.dispose()
  agent.cible?.dispose()
}

contexte.onmessage = (evenement) => {
  const commande = evenement.data
  switch (commande.type) {
    case 'demarrer':
      session++
      vitesse = commande.vitesse
      enCours = true
      void boucle(session, commande.cible, commande.graine, commande.frequenceCible)
      break
    case 'vitesse':
      vitesse = commande.vitesse
      break
    case 'pause':
      enCours = commande.enCours
      break
  }
}
