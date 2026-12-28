import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import * as ort from 'onnxruntime-web'
import { chargerGrille, DIMENSION_IMAGE, dessinerGrille, latentePourPointeur, type Grille, type Latente } from './plan'
import './App.css'

const BASE_URL = import.meta.env.BASE_URL
const MODEL_URL = `${BASE_URL}vae_decodeur.onnx`
const SAMPLES_URL = `${BASE_URL}samples/`

type Survol = { x: number; y: number; z: Latente }

function ChiffreCanvas({ pixels, titre }: { pixels: Float32Array | null; titre: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const context = canvasRef.current?.getContext('2d')
    if (!context || !pixels) return
    const image = context.createImageData(DIMENSION_IMAGE, DIMENSION_IMAGE)
    for (let i = 0; i < pixels.length; i++) {
      const value = Math.round(Math.min(1, Math.max(0, pixels[i])) * 255)
      image.data[4 * i] = value
      image.data[4 * i + 1] = value
      image.data[4 * i + 2] = value
      image.data[4 * i + 3] = 255
    }
    context.putImageData(image, 0, 0)
  }, [pixels])

  return (
    <canvas
      ref={canvasRef}
      width={DIMENSION_IMAGE}
      height={DIMENSION_IMAGE}
      className="digit-canvas"
      role="img"
      aria-label={titre}
    />
  )
}

function App() {
  const [grille, setGrille] = useState<Grille | null>(null)
  const [session, setSession] = useState<ort.InferenceSession | null>(null)
  const [survol, setSurvol] = useState<Survol | null>(null)
  const [epingle, setEpingle] = useState<Survol | null>(null)
  const [decode, setDecode] = useState<Float32Array | null>(null)
  const [erreur, setErreur] = useState('')
  const grilleRef = useRef<HTMLCanvasElement>(null)
  const plan = useRef<HTMLDivElement>(null)

  const demande = useRef<Latente | null>(null)
  const occupe = useRef(false)

  useEffect(() => {
    let active = true
    chargerGrille(SAMPLES_URL)
      .then((chargee) => {
        if (active) setGrille(chargee)
      })
      .catch((error: unknown) => {
        if (active) setErreur(`Impossible de charger le plan pré-généré. ${error instanceof Error ? error.message : String(error)}`)
      })
    ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] })
      .then((created) => {
        if (active) setSession(created)
      })
      .catch((error: unknown) => {
        if (active) setErreur(`Impossible de charger le modèle ONNX (${MODEL_URL}). ${error instanceof Error ? error.message : String(error)}`)
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    if (grille && grilleRef.current) dessinerGrille(grilleRef.current, grille)
  }, [grille])

  const lancerDecodage = useCallback(async () => {
    if (!session || occupe.current) return
    occupe.current = true
    try {
      while (demande.current) {
        const { z1, z2 } = demande.current
        demande.current = null
        const results = await session.run({ z: new ort.Tensor('float32', Float32Array.of(z1, z2), [1, 2]) })
        const sortie = results.image?.data
        if (!(sortie instanceof Float32Array) || sortie.length !== DIMENSION_IMAGE * DIMENSION_IMAGE) {
          throw new Error('La sortie du modèle ne contient pas une image 28 × 28.')
        }
        setDecode(Float32Array.from(sortie))
        setErreur('')
      }
    } catch (error: unknown) {
      setErreur(`Erreur pendant le décodage : ${error instanceof Error ? error.message : String(error)}`)
    } finally {
      occupe.current = false
    }
  }, [session])

  const demanderDecodage = useCallback(
    (z: Latente) => {
      demande.current = z
      void lancerDecodage()
    },
    [lancerDecodage],
  )

  useEffect(() => {
    if (session) demanderDecodage({ z1: 0, z2: 0 })
  }, [session, demanderDecodage])

  useEffect(() => {
    return () => {
      void session?.release()
    }
  }, [session])

  const positionDepuisEvenement = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!grille || !plan.current) return null
    const rect = plan.current.getBoundingClientRect()
    const x = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
    const y = Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))
    return { x, y, z: latentePourPointeur(x, y, grille.borne) }
  }

  const surPointeur = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (epingle) return
    const position = positionDepuisEvenement(event)
    if (!position) return
    setSurvol(position)
    demanderDecodage(position.z)
  }

  const surClic = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (epingle) {
      setEpingle(null)
      return
    }
    const position = positionDepuisEvenement(event)
    if (!position) return
    setEpingle(position)
    demanderDecodage(position.z)
  }

  const affiche = epingle ?? survol
  const coordonnees = affiche ? affiche.z : null

  return (
    <main className="page">
      <header className="topbar">
        <a className="brand" href="#" aria-label="Atelier VAE, accueil">
          <span className="brand-mark">V</span>
          <span>Atelier<span className="brand-light"> VAE</span></span>
        </a>
        <span className="model-pill">
          <span className={`status-dot ${session ? 'ready' : ''}`} />
          {session ? 'Décodeur prêt' : 'Chargement du modèle…'}
        </span>
      </header>

      <section className="intro">
        <h1>Explorez <span>l'espace latent.</span></h1>
        <p className="subtitle">Survolez le plan pour décoder en direct. Cliquez pour épingler un point.</p>
      </section>

      <section className="workspace" aria-label="Plan de l'espace latent et décodage">
        <article className="panel plan-panel">
          <div className="panel-heading">
            <h2>Plan de l'espace latent</h2>
            <span className="onnx-tag">{epingle ? 'Épinglé' : 'Survol'}</span>
          </div>
          <div
            ref={plan}
            className={`plan ${epingle ? 'pinned' : ''}`}
            onPointerMove={surPointeur}
            onPointerLeave={() => {
              if (!epingle) setSurvol(null)
            }}
            onClick={surClic}
            role="application"
            aria-label="Plan de l'espace latent, survolez ou cliquez pour décoder un point"
          >
            <canvas ref={grilleRef} className="plan-canvas" />
            {affiche && (
              <div className="plan-cursor" style={{ left: `${affiche.x * 100}%`, top: `${affiche.y * 100}%` }} />
            )}
          </div>
          <div className="axes">
            <span>z₂ ↑</span>
            <span>z₁ →</span>
          </div>
        </article>

        <article className="panel decode-panel">
          <div className="panel-heading">
            <h2>Image décodée</h2>
            <span className="onnx-tag">ONNX</span>
          </div>
          <ChiffreCanvas pixels={decode} titre="Image décodée à partir du point de l'espace latent" />
          <dl className="coordonnees">
            <div>
              <dt>z₁</dt>
              <dd>{coordonnees ? coordonnees.z1.toFixed(2) : '—'}</dd>
            </div>
            <div>
              <dt>z₂</dt>
              <dd>{coordonnees ? coordonnees.z2.toFixed(2) : '—'}</dd>
            </div>
          </dl>
          <p className="hint">{epingle ? 'Point épinglé. Cliquez sur le plan pour reprendre le survol.' : 'Cliquez sur le plan pour épingler ce point.'}</p>
        </article>
      </section>

      {erreur && <p className="error-message" role="alert">{erreur}</p>}
    </main>
  )
}

export default App
