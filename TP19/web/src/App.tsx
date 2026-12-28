import { useEffect, useMemo, useRef, useState } from 'react'
import * as ort from 'onnxruntime-web'
import { bruiter, champBruit, psnr, TAILLE, type Echantillons } from './denoise'
import './App.css'

const BASE_URL = import.meta.env.BASE_URL
const MODEL_URL = `${BASE_URL}denoiser.onnx`
const SAMPLES_URL = `${BASE_URL}samples/`
const SIGMA_MAX = 0.8

function formatPsnr(value: number | null) {
  if (value === null) return '—'
  return Number.isFinite(value) ? `${value.toFixed(1)} dB` : '∞'
}

function ChiffreCanvas({ pixels, titre }: { pixels: Float32Array | null; titre: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const context = canvasRef.current?.getContext('2d')
    if (!context || !pixels) return
    const image = context.createImageData(TAILLE, TAILLE)
    for (let i = 0; i < pixels.length; i++) {
      const value = Math.round(Math.min(1, Math.max(0, pixels[i])) * 255)
      image.data[4 * i] = value
      image.data[4 * i + 1] = value
      image.data[4 * i + 2] = value
      image.data[4 * i + 3] = 255
    }
    context.putImageData(image, 0, 0)
  }, [pixels])

  return <canvas ref={canvasRef} width={TAILLE} height={TAILLE} className="digit-canvas" role="img" aria-label={titre} />
}

function App() {
  const [echantillons, setEchantillons] = useState<Echantillons | null>(null)
  const [index, setIndex] = useState(0)
  const [sigma, setSigma] = useState(0.4)
  const [champ, setChamp] = useState(() => champBruit())
  const [session, setSession] = useState<ort.InferenceSession | null>(null)
  const [debruite, setDebruite] = useState<Float32Array | null>(null)
  const [erreur, setErreur] = useState('')

  useEffect(() => {
    let active = true
    Promise.all([
      fetch(`${SAMPLES_URL}chiffres.json`).then((response) => response.json() as Promise<{ etiquettes: number[] }>),
      fetch(`${SAMPLES_URL}chiffres.bin`).then((response) => response.arrayBuffer()),
    ])
      .then(([meta, buffer]) => {
        if (active) setEchantillons({ etiquettes: meta.etiquettes, pixels: new Uint8Array(buffer) })
      })
      .catch((error: unknown) => {
        if (active) setErreur(`Impossible de charger les chiffres d'exemple. ${error instanceof Error ? error.message : String(error)}`)
      })
    ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] })
      .then((created) => {
        if (active) setSession(created)
      })
      .catch((error: unknown) => {
        if (active) {
          setErreur(`Impossible de charger le modèle ONNX (${MODEL_URL}). ${error instanceof Error ? error.message : String(error)}`)
        }
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    if (!session) return
    return () => {
      void session.release()
    }
  }, [session])

  const propre = useMemo(() => {
    if (!echantillons) return null
    const debut = index * TAILLE * TAILLE
    return Float32Array.from(echantillons.pixels.subarray(debut, debut + TAILLE * TAILLE), (value) => value / 255)
  }, [echantillons, index])

  const bruite = useMemo(() => (propre ? bruiter(propre, champ, sigma) : null), [propre, champ, sigma])

  useEffect(() => {
    if (!session || !bruite) return
    let active = true
    const tensor = new ort.Tensor('float32', bruite, [1, 1, TAILLE, TAILLE])
    session
      .run({ image: tensor })
      .then((results) => {
        const sortie = results.debruitee?.data
        if (!(sortie instanceof Float32Array) || sortie.length !== TAILLE * TAILLE) {
          throw new Error('La sortie du modèle ne contient pas une image 28 × 28.')
        }
        if (active) {
          setDebruite(Float32Array.from(sortie))
          setErreur('')
        }
      })
      .catch((error: unknown) => {
        if (active) setErreur(`Erreur pendant le débruitage : ${error instanceof Error ? error.message : String(error)}`)
      })
    return () => {
      active = false
    }
  }, [session, bruite])

  const nombre = echantillons?.etiquettes.length ?? 0
  const etiquette = echantillons ? echantillons.etiquettes[index] : null
  const psnrBruite = propre && bruite ? psnr(propre, bruite) : null
  const psnrDebruite = propre && debruite ? psnr(propre, debruite) : null

  return (
    <main className="page">
      <header className="topbar">
        <a className="brand" href="#" aria-label="Atelier MNIST, accueil">
          <span className="brand-mark">8</span>
          <span>Atelier<span className="brand-light"> MNIST</span></span>
        </a>
        <span className="model-pill">
          <span className={`status-dot ${session ? 'ready' : ''}`} />
          {session ? 'Modèle prêt' : 'Chargement du modèle…'}
        </span>
      </header>

      <section className="intro">
        <p className="eyebrow">APPRENTISSAGE AUTOMATIQUE · AUTO-ENCODEUR</p>
        <h1>Bruitez, puis <span>débruitez.</span></h1>
        <p className="subtitle">Un bruit gaussien brouille le chiffre. Le réseau tente de le restaurer.</p>
      </section>

      <section className="controls panel" aria-label="Réglages du bruit">
        <div className="slider-row">
          <label htmlFor="sigma">Niveau de bruit <strong>σ = {sigma.toFixed(2)}</strong></label>
          <input
            id="sigma"
            type="range"
            min={0}
            max={SIGMA_MAX}
            step={0.01}
            value={sigma}
            onChange={(event) => setSigma(Number(event.target.value))}
          />
        </div>
        <div className="buttons">
          <button type="button" className="secondary-button" onClick={() => setChamp(champBruit())}>Nouveau bruit</button>
          <button
            type="button"
            className="primary-button"
            disabled={nombre === 0}
            onClick={() => setIndex((current) => (current + 1) % nombre)}
          >
            Chiffre suivant
          </button>
        </div>
      </section>

      <section className="workspace" aria-label="Comparaison du chiffre original, bruité et débruité">
        <article className="panel result-panel">
          <div className="panel-heading">
            <h2>Original</h2>
            <span className="onnx-tag">{etiquette !== null ? `Chiffre ${etiquette}` : '…'}</span>
          </div>
          <ChiffreCanvas pixels={propre} titre="Chiffre original" />
          <p className="psnr">&nbsp;</p>
        </article>

        <article className="panel result-panel">
          <div className="panel-heading">
            <h2>Bruité</h2>
            <span className="onnx-tag">σ {sigma.toFixed(2)}</span>
          </div>
          <ChiffreCanvas pixels={bruite} titre="Chiffre bruité" />
          <p className="psnr">PSNR {formatPsnr(psnrBruite)}</p>
        </article>

        <article className="panel result-panel">
          <div className="panel-heading">
            <h2>Débruité</h2>
            <span className="onnx-tag">ONNX</span>
          </div>
          <ChiffreCanvas pixels={debruite} titre="Chiffre débruité par le modèle" />
          <p className="psnr">PSNR {formatPsnr(psnrDebruite)}</p>
        </article>
      </section>

      {erreur && <p className="error-message" role="alert">{erreur}</p>}

      <footer>LE MODÈLE TOURNE DANS VOTRE NAVIGATEUR · PSNR PLUS ÉLEVÉ = IMAGE PLUS PROCHE DE L'ORIGINAL</footer>
    </main>
  )
}

export default App
