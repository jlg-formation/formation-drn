import { useEffect, useMemo, useRef, useState } from 'react'
import * as ort from 'onnxruntime-web'
import {
  CLASSES,
  COULEURS,
  calculerMetriques,
  genererScene,
  predire,
  rgbaErreurs,
  rgbaImage,
  rgbaMasque,
  rgbaSuperposition,
  sceneDepuisJson,
} from './segmentation'
import type { Chiffres, Metriques, Scene } from './segmentation'
import './App.css'

const BASE_URL = import.meta.env.BASE_URL
const MODEL_URL = `${BASE_URL}cnn_segmentation.onnx`
const SAMPLES_URL = `${BASE_URL}samples/`
const TAILLE_AFFICHAGE = 64

type SceneChoisie = { titre: string; scene: Scene }
type Resultat = { predite: Uint8Array; metriques: Metriques }

async function chargerDonnees(): Promise<{ scenes: Scene[]; chiffres: Chiffres }> {
  const [reponseScenes, reponseChiffres, reponseOctets] = await Promise.all([
    fetch(`${SAMPLES_URL}scenes.json`),
    fetch(`${SAMPLES_URL}chiffres.json`),
    fetch(`${SAMPLES_URL}chiffres.bin`),
  ])
  for (const reponse of [reponseScenes, reponseChiffres, reponseOctets]) {
    if (!reponse.ok) throw new Error(`HTTP ${reponse.status} pour ${reponse.url}`)
  }
  const scenes = sceneDepuisJson(await reponseScenes.json())
  const { labels } = (await reponseChiffres.json()) as { labels: number[] }
  const octets = new Uint8Array(await reponseOctets.arrayBuffer())
  return { scenes, chiffres: { octets, labels } }
}

function Carte({ titre, pixels, classe = '' }: { titre: string; pixels: Uint8ClampedArray<ArrayBuffer>; classe?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const context = canvasRef.current?.getContext('2d')
    if (!context) return
    context.putImageData(new ImageData(pixels, TAILLE_AFFICHAGE, TAILLE_AFFICHAGE), 0, 0)
  }, [pixels])

  return (
    <figure className={`carte ${classe}`}>
      <canvas ref={canvasRef} width={TAILLE_AFFICHAGE} height={TAILLE_AFFICHAGE} />
      <figcaption>{titre}</figcaption>
    </figure>
  )
}

const pourcentage = (valeur: number) => `${(valeur * 100).toFixed(1)} %`

function App() {
  const sessionRef = useRef<ort.InferenceSession | null>(null)
  const requeteRef = useRef(0)
  const [modelReady, setModelReady] = useState(false)
  const [erreur, setErreur] = useState('')
  const [scenesFixes, setScenesFixes] = useState<Scene[]>([])
  const [chiffres, setChiffres] = useState<Chiffres | null>(null)
  const [choix, setChoix] = useState<SceneChoisie | null>(null)
  const [resultat, setResultat] = useState<Resultat | null>(null)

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
    chargerDonnees()
      .then((donnees) => {
        if (active) {
          setScenesFixes(donnees.scenes)
          setChiffres(donnees.chiffres)
        }
      })
      .catch(() => {
        if (active) setErreur('Données introuvables : lancez mise run tp13:train pour les générer.')
      })
    return () => {
      active = false
      sessionRef.current?.release()
      sessionRef.current = null
    }
  }, [])

  const vignettes = useMemo(() => scenesFixes.map((scene) => rgbaImage(scene.image)), [scenesFixes])

  const visuels = useMemo(() => {
    if (!choix || !resultat) return null
    const { image, masque } = choix.scene
    return {
      image: rgbaImage(image),
      verite: rgbaMasque(masque),
      predite: rgbaMasque(resultat.predite),
      superposition: rgbaSuperposition(image, resultat.predite),
      erreurs: rgbaErreurs(masque, resultat.predite),
    }
  }, [choix, resultat])

  const evaluer = async (titre: string, scene: Scene) => {
    const session = sessionRef.current
    if (!session) return
    const requete = ++requeteRef.current
    setChoix({ titre, scene })
    setResultat(null)
    setErreur('')
    try {
      const predite = await predire(session, scene.image)
      const metriques = calculerMetriques(scene.masque, predite)
      if (requete === requeteRef.current) setResultat({ predite, metriques })
    } catch (error) {
      if (requete === requeteRef.current) {
        setErreur(`Erreur pendant l'inférence : ${error instanceof Error ? error.message : String(error)}`)
      }
    }
  }

  const choisirScene = (index: number) => {
    void evaluer(`Scène ${index + 1}`, scenesFixes[index])
  }

  const sceneAleatoire = () => {
    if (!chiffres) return
    void evaluer('Scène générée dans le navigateur', genererScene(chiffres))
  }

  const metriques = resultat?.metriques

  return (
    <main className="page page-app">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-mark">px</span>
          <span>Atelier<span className="brand-light"> segmentation</span></span>
        </a>
        <nav className="nav" aria-label="Pages">
          <a href="/">Explication</a>
          <a href="/app" aria-current="page">Application</a>
        </nav>
        <span className="model-pill"><span className={`status-dot ${modelReady ? 'ready' : ''}`} />{modelReady ? 'Modèle prêt' : 'Chargement du modèle…'}</span>
      </header>

      <section className="workspace" aria-label="Choisir une scène et la segmenter">
        <div className="panel">
          <div className="panel-heading">
            <div><span className="step">01</span><h2>Votre scène</h2></div>
            <div className="scene-actions">
              <p className="draw-help">Scènes aléatoires : 1 à 3 chiffres MNIST sur fond noir, comme à l'entraînement.</p>
              <button type="button" className="generate-button" onClick={sceneAleatoire} disabled={!modelReady || !chiffres}>
                Générer une scène aléatoire
              </button>
            </div>
          </div>

          <div className="scene-grid" role="group" aria-label="Scènes de test">
            {scenesFixes.map((scene, index) => (
              <button
                key={index}
                type="button"
                className={`scene-button ${choix?.scene === scene ? 'selected' : ''}`}
                onClick={() => choisirScene(index)}
                disabled={!modelReady}
              >
                <Carte titre={`Scène ${index + 1}`} pixels={vignettes[index]} classe="vignette" />
              </button>
            ))}
          </div>
        </div>

        <div className="panel" aria-live="polite">
          <div className="panel-heading">
            <div><span className="step">02</span><h2>Segmentation</h2></div>
            <span className="onnx-tag">ONNX</span>
          </div>

          {visuels ? (
            <>
              <div className="cartes">
                <Carte titre="Image" pixels={visuels.image} />
                <Carte titre="Masque réel" pixels={visuels.verite} />
                <Carte titre="Masque prédit" pixels={visuels.predite} />
                <Carte titre="Superposition" pixels={visuels.superposition} />
                <Carte titre="Erreurs (rouge)" pixels={visuels.erreurs} />
              </div>
              <p className="scene-name">{choix?.titre}</p>
            </>
          ) : (
            <div className="empty-result">
              <div className="empty-icon" aria-hidden="true">?</div>
              <p>Le masque prédit<br />s’affichera ici</p>
              <span>Sélectionnez une scène ou générez-en une.</span>
            </div>
          )}

          <div className="legende" aria-label="Légende des classes">
            {CLASSES.map((nom, classe) => (
              <span key={nom} className="legende-item">
                <span className="pastille" style={{ background: COULEURS[classe] }} />{nom}
              </span>
            ))}
          </div>
        </div>
        <section className="panel metriques" aria-label="Mesures de qualité">
          <div className="panel-heading">
            <div><span className="step">03</span><h2>Mesures</h2></div>
          </div>
          {!metriques && <p className="draw-help">Les mesures apparaîtront après la segmentation.</p>}
          {metriques && (
            <>
          <div className="gros-chiffres">
            <div>
              <span>Pixel accuracy</span>
              <strong>{pourcentage(metriques.pixelAcc)}</strong>
            </div>
            <div>
              <span>mIoU</span>
              <strong>{pourcentage(metriques.mIoU)}</strong>
            </div>
          </div>
          <div className="iou-liste">
            {CLASSES.map((nom, classe) => {
              const valeur = metriques.iou[classe]
              return (
                <div className="iou-ligne" key={nom}>
                  <span>{nom}</span>
                  <div className="iou-piste">
                    <div className="iou-remplissage" style={{ width: `${(valeur ?? 0) * 100}%` }} />
                  </div>
                  <span className="iou-valeur">{valeur === null ? 'absente' : pourcentage(valeur)}</span>
                </div>
              )
            })}
          </div>
            </>
          )}
        </section>
      </section>

      {erreur && <p className="error-message" role="alert">{erreur}</p>}
    </main>
  )
}

export default App
