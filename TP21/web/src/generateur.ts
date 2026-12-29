import * as ort from 'onnxruntime-web'

/** Fichier produit par `mise run tp21:train` (TP21/train.py), servi par vite.config.ts. */
export const CHEMIN_MODELE = `${import.meta.env.BASE_URL}generateur-gan.onnx`

/** Dimension du bruit d'entrée du générateur (doit correspondre à NB_LATENT dans train.py). */
export const DIMENSION_BRUIT = 2

/** Côté d'une image produite par le générateur (MNIST). */
export const TAILLE_IMAGE = 28

/** Le bruit est tiré selon une loi normale centrée réduite : on affiche jusqu'à ±3 écarts-types. */
export const BORNE_BRUIT = 3

let sessionPromise: Promise<ort.InferenceSession> | null = null

function chargerSession(): Promise<ort.InferenceSession> {
  sessionPromise ??= (async () => {
    const reponse = await fetch(CHEMIN_MODELE)
    if (!reponse.ok) {
      throw new Error(`modèle introuvable (${CHEMIN_MODELE}). Lancez « mise run tp21:train » pour le produire.`)
    }
    const session = await ort.InferenceSession.create(new Uint8Array(await reponse.arrayBuffer()), {
      executionProviders: ['wasm'],
    })
    if (!session.inputNames.includes('bruit') || !session.outputNames.includes('image')) {
      throw new Error(`modèle incompatible : entrée « bruit » et sortie « image » attendues (lues : ${session.inputNames.join(', ')} → ${session.outputNames.join(', ')}).`)
    }
    return session
  })()
  sessionPromise.catch(() => {
    sessionPromise = null
  })
  return sessionPromise
}

/** Tire `n` vecteurs de bruit gaussien (loi normale centrée réduite), aplatis en Float32Array. */
export function tirerBruit(n: number): Float32Array {
  const bruits = new Float32Array(n * DIMENSION_BRUIT)
  for (let i = 0; i < bruits.length; i++) {
    const u = 1 - Math.random()
    const v = Math.random()
    bruits[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
  }
  return bruits
}

/**
 * Passe des bruits au générateur.
 * Renvoie `n` images de 28×28 pixels, aplaties, avec des valeurs dans [0, 1] (0 = noir, 1 = blanc).
 */
export async function generer(bruits: Float32Array): Promise<Float32Array> {
  const session = await chargerSession()
  const n = bruits.length / DIMENSION_BRUIT
  const entree = new ort.Tensor('float32', bruits, [n, DIMENSION_BRUIT])
  const sortie = await session.run({ bruit: entree })
  const brut = sortie.image.data as Float32Array
  // Le générateur produit des valeurs dans [-1, 1] (Tanh) : on les ramène dans [0, 1].
  const pixels = new Float32Array(brut.length)
  for (let i = 0; i < brut.length; i++) {
    pixels[i] = (brut[i] + 1) / 2
  }
  return pixels
}
