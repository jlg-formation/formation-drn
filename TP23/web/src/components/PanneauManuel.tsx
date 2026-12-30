import { useEffect, useRef, useState } from 'react'
import { forceAction, initialiser, LONGUEUR_MAX, pasChariot, PAS_TEMPS } from '../rl/cartpole'
import type { EtatChariot } from '../rl/cartpole'
import { Rng } from '../rl/rng'
import { dessinerScene, HAUTEUR_SCENE, LARGEUR_SCENE } from './dessin'

const TOUCHES = ['ArrowLeft', 'ArrowRight']
const INTERVALLE_COMPTEURS_MS = 250

type Compteurs = {
  episode: number
  pas: number
  meilleur: number
}

export function PanneauManuel() {
  const sceneRef = useRef<HTMLCanvasElement>(null)
  const rngRef = useRef<Rng | null>(null)
  const etatRef = useRef<EtatChariot | undefined>(undefined)
  const actionRef = useRef<number | undefined>(undefined)
  const compteursRef = useRef<Compteurs>({ episode: 1, pas: 0, meilleur: 0 })
  const [compteurs, setCompteurs] = useState<Compteurs>({ episode: 1, pas: 0, meilleur: 0 })

  useEffect(() => {
    // Départ aléatoire : un état exactement à l'équilibre ne tomberait jamais.
    const rng = new Rng(Math.floor(Math.random() * 2 ** 32))
    rngRef.current = rng
    const uniforme = () => rng.suivant()
    etatRef.current = initialiser(uniforme)

    let image = 0
    let dernier = performance.now()
    let reste = 0
    const boucle = (maintenant: number) => {
      reste += (maintenant - dernier) / 1000
      dernier = maintenant
      const compteurs = compteursRef.current
      while (reste >= PAS_TEMPS && etatRef.current) {
        reste -= PAS_TEMPS
        const action = actionRef.current
        const force = action === undefined ? 0 : forceAction(action)
        const pas = pasChariot(etatRef.current, force)
        compteurs.pas += 1
        if (pas.termine || compteurs.pas >= LONGUEUR_MAX) {
          compteurs.meilleur = Math.max(compteurs.meilleur, compteurs.pas)
          compteurs.episode += 1
          compteurs.pas = 0
          etatRef.current = initialiser(uniforme)
          reste = 0
          break
        }
        etatRef.current = pas.etat
      }
      const scene = sceneRef.current?.getContext('2d')
      const etat = etatRef.current
      if (scene) {
        dessinerScene(scene, etat && { x: etat.x, theta: etat.theta, action: actionRef.current })
      }
      image = requestAnimationFrame(boucle)
    }
    image = requestAnimationFrame(boucle)

    const mettreAJour = setInterval(() => setCompteurs({ ...compteursRef.current }), INTERVALLE_COMPTEURS_MS)
    return () => {
      cancelAnimationFrame(image)
      clearInterval(mettreAJour)
    }
  }, [])

  useEffect(() => {
    const touchesEnfoncees = new Set<string>()
    const mettreAJourAction = () => {
      const gauche = touchesEnfoncees.has('ArrowLeft')
      const droite = touchesEnfoncees.has('ArrowRight')
      actionRef.current = gauche === droite ? undefined : droite ? 1 : 0
    }
    const enfoncer = (evenement: KeyboardEvent) => {
      // Ne pas capter les flèches quand on édite un champ (ex. la graine).
      if (evenement.target instanceof HTMLInputElement) return
      if (!TOUCHES.includes(evenement.key)) return
      evenement.preventDefault()
      touchesEnfoncees.add(evenement.key)
      mettreAJourAction()
    }
    const relacher = (evenement: KeyboardEvent) => {
      touchesEnfoncees.delete(evenement.key)
      mettreAJourAction()
    }
    const perdreFocus = () => {
      touchesEnfoncees.clear()
      mettreAJourAction()
    }
    window.addEventListener('keydown', enfoncer)
    window.addEventListener('keyup', relacher)
    window.addEventListener('blur', perdreFocus)
    return () => {
      window.removeEventListener('keydown', enfoncer)
      window.removeEventListener('keyup', relacher)
      window.removeEventListener('blur', perdreFocus)
    }
  }, [])

  return (
    <section className="panneau" style={{ borderColor: '#9333ea' }}>
      <header>
        <h2 style={{ color: '#9333ea' }}>Contrôle manuel</h2>
        <p>Flèches ← et → pour pousser le chariot. Sans touche, aucune force : le balai tombe.</p>
      </header>
      <canvas ref={sceneRef} width={LARGEUR_SCENE} height={HAUTEUR_SCENE} className="scene" aria-label="Chariot : contrôle manuel" />
      <dl className="indicateurs">
        <div>
          <dt>Épisode</dt>
          <dd>{compteurs.episode}</dd>
        </div>
        <div>
          <dt>Pas</dt>
          <dd>{compteurs.pas}</dd>
        </div>
        <div>
          <dt>Meilleur</dt>
          <dd>{compteurs.meilleur}</dd>
        </div>
      </dl>
    </section>
  )
}
