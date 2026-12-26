import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import { Breakout, HAUTEUR, LARGEUR, LARGEUR_RAQUETTE, REPETITION_ACTION } from './game/breakout'
import { dessiner } from './game/rendu'
import { chargerModelePython } from './agent/modele-python'
import PageExplication from './PageExplication'
import './App.css'

type Mode = 'arret' | 'modele' | 'jeu'
type Vue = 'jeu' | 'explication'

/** Vitesse de l'observation : nombre de pas de jeu calculés à chaque image (curseur de 1 à VITESSE_MAX). */
const VITESSE_PAR_DEFAUT = 4
const VITESSE_MAX = 20

function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [mode, setMode] = useState<Mode>('arret')
  const [scoreObservation, setScoreObservation] = useState<number | null>(null)
  const [scoreJeu, setScoreJeu] = useState(0)
  const [message, setMessage] = useState('')
  const [vue, setVue] = useState<Vue>('jeu')
  // Modèle ONNX choisi à la main ; absent, on utilise breakout-dqn.onnx servi par Vite.
  const modeleFichierRef = useRef<{ nom: string; octets: Uint8Array } | null>(null)
  const [nomModele, setNomModele] = useState<string | null>(null)
  const [vitesse, setVitesse] = useState(VITESSE_PAR_DEFAUT)
  // Lue à chaque image par la boucle d'observation, pour changer la vitesse sans la relancer.
  const vitesseRef = useRef(VITESSE_PAR_DEFAUT)

  useEffect(() => {
    const contexte = canvasRef.current?.getContext('2d')
    if (contexte) dessiner(contexte, new Breakout())
  }, [])

  useEffect(() => {
    if (mode !== 'modele') return
    let actif = true
    let image = 0
    let action = 1
    const partie = new Breakout()
    chargerModelePython(modeleFichierRef.current?.octets)
      .then((decideur) => {
        if (!actif) return
        const boucle = async () => {
          try {
            for (let i = 0; i < vitesseRef.current && actif; i++) {
              if (partie.pas % REPETITION_ACTION === 0) action = await decideur(partie.observation())
              const { termine } = partie.jouer(action)
              if (termine) {
                setScoreObservation(partie.briquesDetruites)
                partie.reinitialiser()
              }
            }
          } catch (erreur: unknown) {
            if (!actif) return
            setMessage(`Erreur pendant l'observation : ${erreur instanceof Error ? erreur.message : String(erreur)}`)
            setMode('arret')
            return
          }
          if (!actif) return
          const contexte = canvasRef.current?.getContext('2d')
          if (contexte) dessiner(contexte, partie)
          image = requestAnimationFrame(() => void boucle())
        }
        void boucle()
      })
      .catch((erreur: unknown) => {
        if (!actif) return
        setMessage(`Modèle Python indisponible : ${erreur instanceof Error ? erreur.message : String(erreur)}`)
        setMode('arret')
      })
    return () => {
      actif = false
      cancelAnimationFrame(image)
    }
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

  const demarrerJeu = () => {
    if (mode !== 'arret') return
    setMessage('')
    setMode('jeu')
  }

  const arreterJeu = () => setMode('arret')

  const demarrerModelePython = () => {
    if (mode !== 'arret') return
    setScoreObservation(null)
    setMessage('')
    setMode('modele')
  }

  const arreterModelePython = () => setMode('arret')

  const changerVitesse = (evenement: ChangeEvent<HTMLInputElement>) => {
    const nouvelle = Number(evenement.target.value)
    vitesseRef.current = nouvelle
    setVitesse(nouvelle)
  }

  const choisirModelePython = async (evenement: ChangeEvent<HTMLInputElement>) => {
    const fichier = evenement.target.files?.[0]
    if (!fichier) return
    modeleFichierRef.current = { nom: fichier.name, octets: new Uint8Array(await fichier.arrayBuffer()) }
    setNomModele(fichier.name)
    setMessage('')
  }

  const enModele = mode === 'modele'
  const enJeu = mode === 'jeu'
  const occupe = mode !== 'arret'

  // Le jeu reste monté (seulement masqué) pour que l'entraînement continue pendant la lecture de l'explication.
  return (
    <>
    {vue === 'explication' && <PageExplication onRetour={() => setVue('jeu')} />}
    <main className="page" hidden={vue !== 'jeu'}>
      <header className="entete">
        <h1>Casse-briques · agent DQN</h1>
      </header>

      <section className="contenu">
        <div className="scene">
          <canvas ref={canvasRef} width={LARGEUR} height={HAUTEUR} aria-label="Partie de casse-briques" />
          <p className="legende-scene">
            {enJeu
              ? `Partie · ${scoreJeu} brique(s) cassée(s)`
              : enModele
              ? `Modèle Python — dernier épisode : ${scoreObservation ?? '—'} brique(s)`
              : 'Choisissez un mode à droite.'}
          </p>
        </div>

        <aside className="panneau">
          <section>
            <h2>Jouer vous-même</h2>
            <p className="aide">Flèches ← →, Q / D, A / D ou souris.</p>
            <div className="boutons">
              {enJeu ? (
                <button type="button" onClick={arreterJeu}>Arrêter la partie</button>
              ) : (
                <button type="button" className="principal" onClick={demarrerJeu} disabled={occupe}>
                  Jouer
                </button>
              )}
            </div>
          </section>

          <section>
            <h2>1. Modèle entraîné en Python</h2>
            <p className="aide">
              Modèle : {nomModele ?? 'breakout-dqn.onnx (produit par « mise run tp24:train »)'}
            </p>
            <div className="boutons">
              <input type="file" accept=".onnx" onChange={choisirModelePython} disabled={occupe} />
              {enModele ? (
                <button type="button" onClick={arreterModelePython}>Arrêter</button>
              ) : (
                <button type="button" className="principal" onClick={demarrerModelePython} disabled={occupe}>
                  Observer le modèle Python
                </button>
              )}
            </div>
            <label className="aide">
              Vitesse : {vitesse} pas par image
              <input type="range" min={1} max={VITESSE_MAX} step={1} value={vitesse} onChange={changerVitesse} />
            </label>
            {message && <p className="message" role="status">{message}</p>}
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
