import { useCallback, useEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import * as ort from 'onnxruntime-web'
import './App.css'

const MODEL_URL = `${import.meta.env.BASE_URL}mlp_mnist.onnx`
const CANVAS_SIZE = 280
const INPUT_SIZE = 28
const MEAN = 0.1307
const STD = 0.3081
const INFERENCE_INTERVAL_MS = 100

type Prediction = { digit: number; confidence: number; probabilities: number[] }

function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const sessionRef = useRef<ort.InferenceSession | null>(null)
  const drawingRef = useRef(false)
  const inferenceRunningRef = useRef(false)
  const inferencePendingRef = useRef(false)
  const lastInferenceRef = useRef(0)
  const inferenceTimerRef = useRef<number | null>(null)
  const [modelReady, setModelReady] = useState(false)
  const [modelError, setModelError] = useState('')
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
          setModelError(
            `Impossible de charger le modèle ONNX (${MODEL_URL}). Vérifiez que le fichier est présent et que le site est servi par Vite. ${error instanceof Error ? error.message : String(error)}`,
          )
        }
      })
    return () => {
      active = false
      sessionRef.current?.release()
      sessionRef.current = null
    }
  }, [])

  const getContext = () => canvasRef.current?.getContext('2d')

  const prepareCanvas = useCallback(() => {
    const context = getContext()
    if (!context) return
    context.fillStyle = '#000'
    context.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
    context.strokeStyle = '#fff'
    context.lineWidth = 22
    context.lineCap = 'round'
    context.lineJoin = 'round'
  }, [])

  useEffect(() => {
    prepareCanvas()
  }, [prepareCanvas])

  const drawAt = (event: PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    const context = getContext()
    if (!canvas || !context) return
    const bounds = canvas.getBoundingClientRect()
    const x = ((event.clientX - bounds.left) / bounds.width) * canvas.width
    const y = ((event.clientY - bounds.top) / bounds.height) * canvas.height
    context.lineTo(x, y)
    context.stroke()
    requestInference()
  }

  const predict = async () => {
    const session = sessionRef.current
    const canvas = canvasRef.current
    if (!session || !canvas || inferenceRunningRef.current) return
    inferenceRunningRef.current = true
    setModelError('')
    try {
      const smallCanvas = document.createElement('canvas')
      smallCanvas.width = INPUT_SIZE
      smallCanvas.height = INPUT_SIZE
      const context = smallCanvas.getContext('2d', { willReadFrequently: true })
      if (!context) throw new Error('Canvas 2D indisponible.')
      context.drawImage(canvas, 0, 0, INPUT_SIZE, INPUT_SIZE)
      const pixels = context.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data
      const input = new Float32Array(INPUT_SIZE * INPUT_SIZE)
      for (let i = 0; i < input.length; i++) {
        const grayscale = pixels[i * 4] / 255
        input[i] = (grayscale - MEAN) / STD
      }

      const tensor = new ort.Tensor('float32', input, [1, 1, INPUT_SIZE, INPUT_SIZE])
      const results = await session.run({ image: tensor })
      const logits = results.logits?.data
      if (!(logits instanceof Float32Array) || logits.length !== 10) {
        throw new Error('La sortie du modèle ne contient pas 10 scores.')
      }

      const max = Math.max(...logits)
      const exps = Array.from(logits, (value: number) => Math.exp(value - max))
      const total = exps.reduce((sum: number, value: number) => sum + value, 0)
      const probabilities = exps.map((value) => value / total)
      const digit = probabilities.indexOf(Math.max(...probabilities))
      setPrediction({ digit, confidence: probabilities[digit], probabilities })
    } catch (error) {
      setModelError(`Erreur pendant l'inférence : ${error instanceof Error ? error.message : String(error)}`)
    } finally {
      inferenceRunningRef.current = false
      lastInferenceRef.current = performance.now()
      if (inferencePendingRef.current) {
        inferencePendingRef.current = false
        requestInference()
      }
    }
  }

  const requestInference = () => {
    if (!sessionRef.current) return
    if (inferenceRunningRef.current) {
      inferencePendingRef.current = true
      return
    }
    if (inferenceTimerRef.current !== null) {
      window.clearTimeout(inferenceTimerRef.current)
    }
    const elapsed = performance.now() - lastInferenceRef.current
    const delay = Math.max(0, INFERENCE_INTERVAL_MS - elapsed)
    inferenceTimerRef.current = window.setTimeout(() => {
      inferenceTimerRef.current = null
      void predict()
    }, delay)
  }

  const startDrawing = (event: PointerEvent<HTMLCanvasElement>) => {
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    drawingRef.current = true
    const context = getContext()
    const bounds = event.currentTarget.getBoundingClientRect()
    context?.beginPath()
    context?.moveTo(
      ((event.clientX - bounds.left) / bounds.width) * event.currentTarget.width,
      ((event.clientY - bounds.top) / bounds.height) * event.currentTarget.height,
    )
    drawAt(event)
  }

  const stopDrawing = () => {
    drawingRef.current = false
    getContext()?.closePath()
  }

  const clearCanvas = () => {
    inferencePendingRef.current = false
    if (inferenceTimerRef.current !== null) {
      window.clearTimeout(inferenceTimerRef.current)
      inferenceTimerRef.current = null
    }
    prepareCanvas()
    setPrediction(null)
  }

  return (
    <main className="page">
      <header className="topbar">
        <a className="brand" href="#" aria-label="Atelier MNIST, accueil">
          <span className="brand-mark">8</span>
          <span>Atelier<span className="brand-light"> MNIST</span></span>
        </a>
        <span className="model-pill"><span className={`status-dot ${modelReady ? 'ready' : ''}`} />{modelReady ? 'Modèle prêt' : 'Chargement du modèle…'}</span>
      </header>

      <section className="intro">
        <p className="eyebrow">APPRENTISSAGE AUTOMATIQUE · MNIST</p>
        <h1>À vous de <span>dessiner.</span></h1>
        <p className="subtitle">Tracez un chiffre et voyez ce que le réseau neuronal reconnaît.</p>
      </section>

      <section className="workspace" aria-label="Dessiner et reconnaître un chiffre">
        <div className="draw-panel panel">
          <div className="panel-heading">
            <div><span className="step">01</span><h2>Votre dessin</h2></div>
            <button type="button" className="clear-button" onClick={clearCanvas}>Effacer <span aria-hidden="true">↺</span></button>
          </div>
          <div className="canvas-wrap">
            <canvas
              ref={canvasRef}
              width={CANVAS_SIZE}
              height={CANVAS_SIZE}
              aria-label="Zone de dessin tactile ou à la souris"
              onPointerDown={startDrawing}
              onPointerMove={(event) => drawingRef.current && drawAt(event)}
              onPointerUp={stopDrawing}
              onPointerCancel={stopDrawing}
            />
            <span className="canvas-hint">DESSINEZ ICI</span>
          </div>
          <p className="draw-help">{modelReady ? 'La prédiction se met à jour pendant que vous dessinez' : 'Utilisez votre souris ou votre doigt'}</p>
        </div>

        <div className="result-panel panel" aria-live="polite">
          <div className="panel-heading">
            <div><span className="step">02</span><h2>Prédiction</h2></div>
            <span className="onnx-tag">ONNX</span>
          </div>
          {prediction ? (
            <div className="result-content">
              <p className="result-caption">LE RÉSEAU PENSE QUE C’EST</p>
              <div className="digit-result">{prediction.digit}</div>
              <p className="confidence">{(prediction.confidence * 100).toFixed(1)}<span>%</span> de confiance</p>
              <div className="probabilities">
                {prediction.probabilities.map((value, digit) => (
                  <div className="probability-row" key={digit}>
                    <span className="probability-digit">{digit}</span>
                    <div className="probability-track"><div className={`probability-fill ${digit === prediction.digit ? 'selected' : ''}`} style={{ width: `${value * 100}%` }} /></div>
                    <span className="probability-value">{(value * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="empty-result">
              <div className="empty-icon" aria-hidden="true">?</div>
              <p>Votre prédiction<br />s’affichera ici</p>
              <span>Commencez à dessiner pour voir la prédiction en direct.</span>
            </div>
          )}
        </div>
      </section>

      {modelError && <p className="error-message" role="alert">{modelError}</p>}

      <section className="info-strip" aria-label="À propos du modèle">
        <div className="info-item"><span className="info-icon">✳</span><div><strong>Un réseau entraîné</strong><span>sur des milliers de chiffres</span></div></div>
        <span className="info-divider" />
        <div className="info-item"><span className="info-icon">⌘</span><div><strong>Inférence locale</strong><span>votre dessin reste privé</span></div></div>
        <span className="info-divider" />
        <div className="info-item"><span className="network-shape">784 → 128 → 10</span><div><strong>MLP · MNIST</strong><span>Le modèle de notre TP</span></div></div>
      </section>

      <footer>FAIT POUR EXPLORER · LE MODÈLE TOURNE DANS VOTRE NAVIGATEUR</footer>
    </main>
  )
}

export default App
