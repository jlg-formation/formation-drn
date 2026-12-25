import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent } from 'react'
import * as ort from 'onnxruntime-web'
import { CLASSES, TAILLE_ENTREE, preparerImage } from './preprocessing'
import './App.css'

const BASE_URL = import.meta.env.BASE_URL
const MODEL_URL = `${BASE_URL}cnn_cifar10.onnx`
const SAMPLES_URL = `${BASE_URL}samples/samples.json`

type Exemple = { file: string; label: number; name: string }
type ImageChoisie = { url: string; titre: string; vraieClasse?: number; depuisFichier: boolean }
type Prediction = { classe: number; confiance: number; probabilites: number[] }

function chargerImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image()
    image.onload = () => resolve(image)
    image.onerror = () => reject(new Error(`Impossible de lire l'image ${url}.`))
    image.src = url
  })
}

function softmax(logits: Float32Array): number[] {
  const max = Math.max(...logits)
  const exps = Array.from(logits, (value) => Math.exp(value - max))
  const total = exps.reduce((sum, value) => sum + value, 0)
  return exps.map((value) => value / total)
}

function App() {
  const sessionRef = useRef<ort.InferenceSession | null>(null)
  const requeteRef = useRef(0)
  const [modelReady, setModelReady] = useState(false)
  const [erreur, setErreur] = useState('')
  const [exemples, setExemples] = useState<Exemple[]>([])
  const [image, setImage] = useState<ImageChoisie | null>(null)
  const [prediction, setPrediction] = useState<Prediction | null>(null)

  useEffect(() => {
    let active = true
    ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] })
      .then((session) => {
        if (active) {
          sessionRef.current = session
          setModelReady(true)
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setErreur(
            `Impossible de charger le modèle ONNX (${MODEL_URL}). Vérifiez que le fichier est présent et que le site est servi par Vite. ${error instanceof Error ? error.message : String(error)}`,
          )
        }
      })
    fetch(SAMPLES_URL)
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        return response.json() as Promise<Exemple[]>
      })
      .then((liste) => {
        if (active) setExemples(liste)
      })
      .catch(() => {
        if (active) setErreur('Exemples introuvables : lancez mise run tp12:train pour les générer.')
      })
    return () => {
      active = false
      sessionRef.current?.release()
      sessionRef.current = null
    }
  }, [])

  useEffect(() => {
    return () => {
      if (image?.depuisFichier) URL.revokeObjectURL(image.url)
    }
  }, [image])

  const classer = async (url: string) => {
    const session = sessionRef.current
    if (!session) return
    const requete = ++requeteRef.current
    setPrediction(null)
    setErreur('')
    try {
      const entree = preparerImage(await chargerImage(url))
      const tenseur = new ort.Tensor('float32', entree, [1, 3, TAILLE_ENTREE, TAILLE_ENTREE])
      const resultats = await session.run({ image: tenseur })
      const logits = resultats.logits?.data
      if (!(logits instanceof Float32Array) || logits.length !== CLASSES.length) {
        throw new Error(`La sortie du modèle ne contient pas ${CLASSES.length} scores.`)
      }
      const probabilites = softmax(logits)
      const classe = probabilites.indexOf(Math.max(...probabilites))
      if (requete === requeteRef.current) {
        setPrediction({ classe, confiance: probabilites[classe], probabilites })
      }
    } catch (error) {
      if (requete === requeteRef.current) {
        setErreur(`Erreur pendant l'inférence : ${error instanceof Error ? error.message : String(error)}`)
      }
    }
  }

  const choisirExemple = (exemple: Exemple) => {
    const choix = {
      url: `${BASE_URL}samples/${exemple.file}`,
      titre: `Exemple : ${CLASSES[exemple.label]}`,
      vraieClasse: exemple.label,
      depuisFichier: false,
    }
    setImage(choix)
    void classer(choix.url)
  }

  const importerFichier = (event: ChangeEvent<HTMLInputElement>) => {
    const fichier = event.target.files?.[0]
    event.target.value = ''
    if (!fichier) return
    const choix = { url: URL.createObjectURL(fichier), titre: fichier.name, depuisFichier: true }
    setImage(choix)
    void classer(choix.url)
  }

  const classePredite = prediction ? CLASSES[prediction.classe] : null

  return (
    <main className="page">
      <header className="topbar">
        <span className="brand">
          <span className="brand-mark">10</span>
          <span>Atelier<span className="brand-light"> CIFAR-10</span></span>
        </span>
        <span className="model-pill"><span className={`status-dot ${modelReady ? 'ready' : ''}`} />{modelReady ? 'Modèle prêt' : 'Chargement du modèle…'}</span>
      </header>

      <section className="intro">
        <p className="eyebrow">APPRENTISSAGE AUTOMATIQUE · CIFAR-10</p>
        <h1>Que <span>reconnaît</span> le réseau ?</h1>
        <p className="subtitle">Choisissez une image du jeu de test ou importez la vôtre, puis observez la classe prédite.</p>
      </section>

      <section className="workspace" aria-label="Choisir et classer une image">
        <div className="panel">
          <div className="panel-heading">
            <div><span className="step">01</span><h2>Votre image</h2></div>
          </div>

          <div className="sample-grid" role="group" aria-label="Exemples du jeu de test">
            {exemples.map((exemple) => (
              <button
                key={exemple.file}
                type="button"
                className={`sample ${image?.url.endsWith(exemple.file) ? 'selected' : ''}`}
                onClick={() => choisirExemple(exemple)}
                disabled={!modelReady}
              >
                <img src={`${BASE_URL}samples/${exemple.file}`} alt={`Exemple : ${exemple.name}`} />
                <span>{exemple.name}</span>
              </button>
            ))}
          </div>

          <label className="import-button">
            Importer une image
            <input type="file" accept="image/*" onChange={importerFichier} disabled={!modelReady} />
          </label>
          <p className="draw-help">L'image est recadrée au centre puis réduite à 32 × 32 pixels, la taille attendue par le réseau.</p>
        </div>

        <div className="panel" aria-live="polite">
          <div className="panel-heading">
            <div><span className="step">02</span><h2>Prédiction</h2></div>
            <span className="onnx-tag">ONNX</span>
          </div>

          {image && (
            <div className="preview">
              <img src={image.url} alt={image.titre} />
              <span>{image.titre}</span>
            </div>
          )}

          {prediction ? (
            <div className="result-content">
              <p className="result-caption">LE RÉSEAU PENSE QUE C’EST</p>
              <div className="class-result">{classePredite}</div>
              <p className="confidence">{(prediction.confiance * 100).toFixed(1)}<span>%</span> de confiance</p>
              {image?.vraieClasse !== undefined && (
                <p className="truth">
                  Vraie classe : {CLASSES[image.vraieClasse]}{' '}
                  <strong className={image.vraieClasse === prediction.classe ? 'good' : 'bad'}>
                    {image.vraieClasse === prediction.classe ? '✓ correct' : '✗ raté'}
                  </strong>
                </p>
              )}
              <div className="probabilities">
                {prediction.probabilites.map((value, classe) => (
                  <div className="probability-row" key={CLASSES[classe]}>
                    <span className="probability-name">{CLASSES[classe]}</span>
                    <div className="probability-track"><div className={`probability-fill ${classe === prediction.classe ? 'selected' : ''}`} style={{ width: `${value * 100}%` }} /></div>
                    <span className="probability-value">{(value * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="empty-result">
              <div className="empty-icon" aria-hidden="true">?</div>
              <p>Votre prédiction<br />s’affichera ici</p>
              <span>Sélectionnez un exemple ou importez une image.</span>
            </div>
          )}
        </div>
      </section>

      {erreur && <p className="error-message" role="alert">{erreur}</p>}

      <section className="info-strip" aria-label="À propos du modèle">
        <div className="info-item"><span className="info-icon">✳</span><div><strong>Un réseau entraîné</strong><span>sur 45 000 images couleur</span></div></div>
        <span className="info-divider" />
        <div className="info-item"><span className="info-icon">⌘</span><div><strong>Inférence locale</strong><span>votre image reste privée</span></div></div>
        <span className="info-divider" />
        <div className="info-item"><span className="network-shape">Conv ×3 → 256 → 10</span><div><strong>CNN · CIFAR-10</strong><span>Le modèle du TP12</span></div></div>
      </section>

      <footer>FAIT POUR EXPLORER · LE MODÈLE TOURNE DANS VOTRE NAVIGATEUR</footer>
    </main>
  )
}

export default App
