import { useEffect, useRef, useState } from 'react'
import * as tf from '@tensorflow/tfjs'
import { Breakout, COLONNES, HAUTEUR, LARGEUR, LARGEUR_RAQUETTE, LIGNES } from './game/breakout'
import { dessiner } from './game/rendu'
import { AgentDQN } from './agent/dqn'
import { Entrainement, type Statistiques } from './agent/entrainement'
import PageExplication from './PageExplication'
import './App.css'

type Mode = 'arret' | 'entrainement' | 'observation' | 'jeu'
type Vue = 'jeu' | 'explication'

const SCORE_MAXIMAL = LIGNES * COLONNES
/** Cadence de l'observation : nombre de pas de jeu calculés à chaque image. */
const PAS_OBSERVATION_PAR_IMAGE = 20
const STATISTIQUES_INITIALES: Statistiques = {
  episodes: 0,
  pas: 0,
  epsilon: 1,
  meilleurScore: 0,
  scoreMoyen: 0,
  scores: [],
  perte: null,
}

function CourbeScores({ scores }: { scores: number[] }) {
  if (scores.length < 2) {
    return <p className="aide">La courbe des scores apparaîtra après quelques épisodes.</p>
  }
  const largeur = 400
  const hauteur = 120
  const points = scores
    .map((score, i) => `${(i / (scores.length - 1)) * largeur},${hauteur - (score / SCORE_MAXIMAL) * hauteur}`)
    .join(' ')
  return (
    <svg className="courbe" viewBox={`0 0 ${largeur} ${hauteur}`} role="img" aria-label="Briques détruites par épisode">
      <polyline points={points} />
    </svg>
  )
}

function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const agentRef = useRef<AgentDQN | null>(null)
  const entrainementRef = useRef<Entrainement | null>(null)
  const [pret, setPret] = useState(false)
  const [backend, setBackend] = useState('')
  const [mode, setMode] = useState<Mode>('arret')
  const [stats, setStats] = useState<Statistiques>(STATISTIQUES_INITIALES)
  const [scoreObservation, setScoreObservation] = useState<number | null>(null)
  const [scoreJeu, setScoreJeu] = useState(0)
  const [message, setMessage] = useState('')
  const [afficherPartie, setAfficherPartie] = useState(false)
  const [vue, setVue] = useState<Vue>('jeu')

  const creerAgent = () => {
    const agent = new AgentDQN()
    agentRef.current = agent
    const entrainement = new Entrainement(agent, (nouvellesStats, partie) => {
      const contexte = canvasRef.current?.getContext('2d')
      if (contexte && entrainementRef.current?.afficherPartie) dessiner(contexte, partie)
      setStats(nouvellesStats)
    })
    entrainementRef.current = entrainement
    const contexte = canvasRef.current?.getContext('2d')
    if (contexte) dessiner(contexte, entrainement.partie)
  }

  useEffect(() => {
    let actif = true
    tf.ready()
      .then(() => {
        if (!actif) return
        creerAgent()
        setBackend(tf.getBackend())
        setPret(true)
      })
      .catch((erreur: unknown) => {
        if (actif) setMessage(`TensorFlow.js n'a pas pu démarrer : ${erreur instanceof Error ? erreur.message : String(erreur)}`)
      })
    return () => {
      actif = false
      entrainementRef.current?.arreter()
    }
  }, [])

  // Observation : l'agent joue en mode glouton (sans exploration) à chaque image.
  useEffect(() => {
    if (mode !== 'observation') return
    const agent = agentRef.current
    if (!agent) return
    const partie = new Breakout()
    let image = 0
    const boucle = () => {
      for (let i = 0; i < PAS_OBSERVATION_PAR_IMAGE; i++) {
        const { termine } = partie.jouer(agent.actionGloutonne(partie.observation()))
        if (termine) {
          setScoreObservation(partie.briquesDetruites)
          partie.reinitialiser()
        }
      }
      const contexte = canvasRef.current?.getContext('2d')
      if (contexte) dessiner(contexte, partie)
      image = requestAnimationFrame(boucle)
    }
    boucle()
    return () => cancelAnimationFrame(image)
  }, [mode])

  // Mode jeu : vous jouez au clavier (flèches, Q/D ou A/D) ou à la souris, à raison d'un pas par image.
  useEffect(() => {
    if (mode !== 'jeu') return
    const canevas = canvasRef.current
    if (!canevas) return
    const partie = new Breakout()
    const touches = { gauche: false, droite: false }
    let cibleSouris: number | null = null
    let dernierScore = 0
    let image = 0

    const toucheClavier = (evenement: KeyboardEvent, enfoncee: boolean) => {
      const touche = evenement.key.toLowerCase()
      if (touche === 'arrowleft' || touche === 'q' || touche === 'a') touches.gauche = enfoncee
      else if (touche === 'arrowright' || touche === 'd') touches.droite = enfoncee
      else return
      evenement.preventDefault()
    }
    const surToucheBas = (evenement: KeyboardEvent) => toucheClavier(evenement, true)
    const surToucheHaut = (evenement: KeyboardEvent) => toucheClavier(evenement, false)
    const surSouris = (evenement: PointerEvent) => {
      const rectangle = canevas.getBoundingClientRect()
      cibleSouris = ((evenement.clientX - rectangle.left) / rectangle.width) * LARGEUR
    }
    const sansCommande = () => {
      touches.gauche = false
      touches.droite = false
      cibleSouris = null
    }

    const actionChoisie = (): number => {
      if (touches.gauche !== touches.droite) return touches.gauche ? 0 : 2
      if (cibleSouris === null) return 1
      const ecart = cibleSouris - (partie.raquette + LARGEUR_RAQUETTE / 2)
      if (Math.abs(ecart) < 2) return 1
      return ecart < 0 ? 0 : 2
    }

    const boucle = () => {
      const { termine } = partie.jouer(actionChoisie())
      if (partie.briquesDetruites !== dernierScore) {
        dernierScore = partie.briquesDetruites
        setScoreJeu(dernierScore)
      }
      if (termine) {
        setMessage(`Partie terminée : ${partie.briquesDetruites} brique(s) cassée(s). Nouvelle partie.`)
        partie.reinitialiser()
        dernierScore = 0
        setScoreJeu(0)
      }
      const contexte = canevas.getContext('2d')
      if (contexte) dessiner(contexte, partie)
      image = requestAnimationFrame(boucle)
    }

    window.addEventListener('keydown', surToucheBas)
    window.addEventListener('keyup', surToucheHaut)
    window.addEventListener('blur', sansCommande)
    canevas.addEventListener('pointermove', surSouris)
    canevas.addEventListener('pointerleave', sansCommande)
    boucle()
    return () => {
      cancelAnimationFrame(image)
      window.removeEventListener('keydown', surToucheBas)
      window.removeEventListener('keyup', surToucheHaut)
      window.removeEventListener('blur', sansCommande)
      canevas.removeEventListener('pointermove', surSouris)
      canevas.removeEventListener('pointerleave', sansCommande)
    }
  }, [mode])

  const changerAffichagePartie = (actif: boolean) => {
    setAfficherPartie(actif)
    if (entrainementRef.current) entrainementRef.current.afficherPartie = actif
  }

  const demarrerEntrainement = () => {
    const entrainement = entrainementRef.current
    if (!entrainement || mode !== 'arret') return
    setMode('entrainement')
    setMessage('')
    // Le mode ne repasse à « arrêt » qu'à la fin réelle de la boucle, pour ne jamais toucher le modèle pendant un calcul.
    entrainement
      .lancer()
      .catch((erreur: unknown) => {
        setMessage(`L'entraînement s'est interrompu : ${erreur instanceof Error ? erreur.message : String(erreur)}`)
      })
      .finally(() => setMode('arret'))
  }

  const arreterEntrainement = () => {
    entrainementRef.current?.arreter()
  }

  const demarrerJeu = () => {
    if (mode !== 'arret') return
    setMessage('')
    setMode('jeu')
  }

  const arreterJeu = () => setMode('arret')

  const demarrerObservation = () => {
    if (mode !== 'arret') return
    setScoreObservation(null)
    setMode('observation')
  }

  const arreterObservation = () => setMode('arret')

  const sauvegarder = async () => {
    const agent = agentRef.current
    if (!agent) return
    await agent.sauvegarder()
    setMessage('Modèle sauvegardé dans le navigateur (IndexedDB).')
  }

  const charger = async () => {
    const agent = agentRef.current
    if (!agent || mode !== 'arret') return
    const modele = await AgentDQN.chargerSauvegarde()
    if (!modele) {
      setMessage('Aucune sauvegarde trouvée : entraînez puis sauvegardez un modèle.')
      return
    }
    agent.chargerPoids(modele)
    setMessage('Modèle sauvegardé chargé.')
  }

  const reinitialiser = () => {
    if (mode !== 'arret') return
    agentRef.current?.dispose()
    creerAgent()
    if (entrainementRef.current) entrainementRef.current.afficherPartie = afficherPartie
    setStats(STATISTIQUES_INITIALES)
    setScoreObservation(null)
    setMessage('Nouvel agent créé avec des poids aléatoires.')
  }

  const enEntrainement = mode === 'entrainement'
  const enObservation = mode === 'observation'
  const enJeu = mode === 'jeu'
  const occupe = mode !== 'arret'

  // Le jeu reste monté (seulement masqué) pour que l'entraînement continue pendant la lecture de l'explication.
  return (
    <>
    {vue === 'explication' && <PageExplication onRetour={() => setVue('jeu')} />}
    <main className="page" hidden={vue !== 'jeu'}>
      <header className="entete">
        <h1>Casse-briques · agent DQN</h1>
        <span className="statut">
          <span className={`point ${pret ? 'pret' : ''}`} />
          {pret ? `TensorFlow.js prêt (${backend})` : 'Initialisation…'}
        </span>
      </header>

      <section className="contenu">
        <div className="scene">
          <canvas ref={canvasRef} width={LARGEUR} height={HAUTEUR} aria-label="Partie de casse-briques" />
          <p className="legende-scene">
            {enJeu
              ? `Partie · ${scoreJeu} brique(s) cassée(s)`
              : enObservation
              ? `Observation — dernier épisode : ${scoreObservation ?? '—'} brique(s)`
              : `Épisode ${stats.episodes + 1} · ${stats.pas} pas d'entraînement`}
          </p>
        </div>

        <aside className="panneau">
          <section>
            <h2>1. Entraîner</h2>
            <div className="boutons">
              {enEntrainement ? (
                <button type="button" onClick={arreterEntrainement}>Arrêter</button>
              ) : (
                <button type="button" className="principal" onClick={demarrerEntrainement} disabled={!pret || occupe}>
                  Entraîner
                </button>
              )}
            </div>
            <label className="case">
              <input type="checkbox" checked={afficherPartie} onChange={(e) => changerAffichagePartie(e.target.checked)} />
              Afficher la partie pendant l'entraînement
            </label>
          </section>

          <section>
            <h2>Jouer vous-même</h2>
            <p className="aide">Flèches ← →, Q / D, A / D ou souris.</p>
            <div className="boutons">
              {enJeu ? (
                <button type="button" onClick={arreterJeu}>Arrêter la partie</button>
              ) : (
                <button type="button" className="principal" onClick={demarrerJeu} disabled={!pret || occupe}>
                  Jouer
                </button>
              )}
            </div>
          </section>

          <section>
            <h2>2. Observer l'agent</h2>
            <p className="aide">Action la plus probable, sans exploration.</p>
            <div className="boutons">
              {enObservation ? (
                <button type="button" onClick={arreterObservation}>Arrêter l'observation</button>
              ) : (
                <button type="button" className="principal" onClick={demarrerObservation} disabled={!pret || occupe}>
                  Observer
                </button>
              )}
            </div>
          </section>

          <section>
            <h2>3. Modèle</h2>
            <div className="boutons">
              <button type="button" onClick={sauvegarder} disabled={!pret || enEntrainement}>Sauvegarder</button>
              <button type="button" onClick={charger} disabled={!pret || occupe}>Charger</button>
              <button type="button" onClick={reinitialiser} disabled={!pret || occupe}>Réinitialiser</button>
            </div>
            {message && <p className="message" role="status">{message}</p>}
          </section>
        </aside>

        <aside className="panneau">
          <section>
            <h2>Statistiques</h2>
            <dl className="stats">
              <div><dt>Épisodes</dt><dd>{stats.episodes}</dd></div>
              <div><dt>Pas</dt><dd>{stats.pas}</dd></div>
              <div><dt>Exploration ε</dt><dd>{stats.epsilon.toFixed(2)}</dd></div>
              <div><dt>Meilleur score</dt><dd>{stats.meilleurScore} / {SCORE_MAXIMAL}</dd></div>
              <div><dt>Moyenne (20 derniers)</dt><dd>{stats.scoreMoyen.toFixed(1)}</dd></div>
              <div><dt>Perte</dt><dd>{stats.perte === null ? '—' : stats.perte.toFixed(4)}</dd></div>
            </dl>
            <CourbeScores scores={stats.scores} />
          </section>

          <a className="lien" href="#explication" onClick={(e) => { e.preventDefault(); setVue('explication') }}>
            Comment l'agent apprend →
          </a>
        </aside>
      </section>
    </main>
    </>
  )
}

export default App
