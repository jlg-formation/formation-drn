import { useEffect, useRef, useState } from 'react'
import { LONGUEUR_MAX } from '../rl/cartpole'
import type { CommandeWorker, MessageWorker, Instantane } from '../rl/messages'
import { dessinerCourbe, dessinerScene, HAUTEUR_COURBE, HAUTEUR_SCENE, LARGEUR_COURBE, LARGEUR_SCENE, moyenneRecente } from './dessin'

const MAX_EPISODES_CONSERVES = 3000
const INTERVALLE_METRIQUES_MS = 250
const INTERVALLE_DESSIN_MS = 33

type Props = {
  titre: string
  description: string
  couleur: string
  cible: boolean
  graine: number
  vitesse: number
  enCours: boolean
  session: number
  // Seul le réseau cible en a besoin : le modifier ne relance pas l'agent simple.
  frequenceCible?: number
}

type Metriques = {
  episode: number
  pas: number
  epsilon: number
  perte: number
  meilleur: number
  moyenne: number
}

const METRIQUES_VIDES: Metriques = { episode: 0, pas: 0, epsilon: 1, perte: 0, meilleur: 0, moyenne: 0 }

export function PanneauAgent({ titre, description, couleur, cible, graine, vitesse, enCours, session, frequenceCible }: Props) {
  const workerRef = useRef<Worker | null>(null)
  const vitesseRef = useRef(vitesse)
  const etatRef = useRef<Instantane | undefined>(undefined)
  const longueursRef = useRef<number[]>([])
  const nombreEpisodesRef = useRef(0)
  const sceneRef = useRef<HTMLCanvasElement>(null)
  const courbeRef = useRef<HTMLCanvasElement>(null)
  const [metriques, setMetriques] = useState<Metriques>(METRIQUES_VIDES)

  useEffect(() => {
    etatRef.current = undefined
    longueursRef.current = []
    nombreEpisodesRef.current = 0
    const worker = new Worker(new URL('../rl/agent.worker.ts', import.meta.url), { type: 'module' })
    workerRef.current = worker
    worker.onmessage = (evenement: MessageEvent<MessageWorker>) => {
      const message = evenement.data
      if (message.type === 'etat') {
        etatRef.current = message
        return
      }
      const longueurs = longueursRef.current
      nombreEpisodesRef.current++
      longueurs.push(message.longueur)
      if (longueurs.length > MAX_EPISODES_CONSERVES) longueurs.splice(0, longueurs.length - MAX_EPISODES_CONSERVES)
    }
    const commande: CommandeWorker = {
      type: 'demarrer',
      cible,
      graine,
      vitesse: vitesseRef.current,
      frequenceCible: frequenceCible ?? 0,
    }
    worker.postMessage(commande)
    return () => worker.terminate()
  }, [cible, graine, session, frequenceCible])

  useEffect(() => {
    vitesseRef.current = vitesse
    const commande: CommandeWorker = { type: 'vitesse', vitesse }
    workerRef.current?.postMessage(commande)
  }, [vitesse])

  useEffect(() => {
    const commande: CommandeWorker = { type: 'pause', enCours }
    workerRef.current?.postMessage(commande)
  }, [enCours])

  useEffect(() => {
    // On ne redessine que si l'état ou la liste des épisodes a changé, pour ne pas consommer de CPU à l'arrêt.
    let image = 0
    let dernierEtat: Instantane | undefined | null = null
    let dernierNombre = -1
    let dernierDessin = 0
    const dessiner = (maintenant: number) => {
      image = requestAnimationFrame(dessiner)
      if (maintenant - dernierDessin < INTERVALLE_DESSIN_MS) return
      const etat = etatRef.current
      const nombre = nombreEpisodesRef.current
      if (etat === dernierEtat && nombre === dernierNombre) return
      dernierDessin = maintenant
      const scene = sceneRef.current?.getContext('2d')
      const courbe = courbeRef.current?.getContext('2d')
      if (scene && etat !== dernierEtat) {
        dessinerScene(scene, etat && { x: etat.x, theta: etat.theta, q: etat.q, action: etat.action })
      }
      if (courbe && nombre !== dernierNombre) dessinerCourbe(courbe, longueursRef.current, couleur)
      dernierEtat = etat
      dernierNombre = nombre
    }
    image = requestAnimationFrame(dessiner)
    return () => cancelAnimationFrame(image)
  }, [couleur])

  useEffect(() => {
    const mettreAJour = setInterval(() => {
      const etat = etatRef.current
      const longueurs = longueursRef.current
      setMetriques({
        episode: etat?.episode ?? 0,
        pas: etat?.pas ?? 0,
        epsilon: etat?.epsilon ?? 1,
        perte: etat?.dernierePerte ?? 0,
        meilleur: longueurs.reduce((max, v) => Math.max(max, v), 0),
        moyenne: moyenneRecente(longueurs),
      })
    }, INTERVALLE_METRIQUES_MS)
    return () => clearInterval(mettreAJour)
  }, [])

  return (
    <section className="panneau" style={{ borderColor: couleur }}>
      <header>
        <h2 style={{ color: couleur }}>{titre}</h2>
        <p>{description}</p>
      </header>
      <canvas ref={sceneRef} width={LARGEUR_SCENE} height={HAUTEUR_SCENE} className="scene" aria-label={`Chariot : ${titre}`} />
      <canvas ref={courbeRef} width={LARGEUR_COURBE} height={HAUTEUR_COURBE} className="courbe" aria-label={`Durée des épisodes : ${titre}`} />
      <dl className="indicateurs">
        <div>
          <dt>Épisode</dt>
          <dd>{metriques.episode}</dd>
        </div>
        <div>
          <dt>Pas</dt>
          <dd>{metriques.pas}</dd>
        </div>
        <div>
          <dt>Moyenne (20)</dt>
          <dd>{metriques.moyenne.toFixed(0)}</dd>
        </div>
        <div>
          <dt>Meilleur</dt>
          <dd>{metriques.meilleur}</dd>
        </div>
        <div>
          <dt>ε (exploration)</dt>
          <dd>{metriques.epsilon.toFixed(2)}</dd>
        </div>
        <div>
          <dt>Perte</dt>
          <dd>{metriques.perte.toFixed(4)}</dd>
        </div>
      </dl>
      <p className="note">
        Un épisode dure jusqu'à {LONGUEUR_MAX} pas au maximum ; la courbe fine montre chaque épisode, la courbe épaisse leur moyenne glissante.
      </p>
    </section>
  )
}
