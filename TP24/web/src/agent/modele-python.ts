import * as ort from 'onnxruntime-web'

/** Fichier produit par `mise run tp24:train` (TP24/train.py), servi par vite.config.ts. */
export const CHEMIN_MODELE_PYTHON = `${import.meta.env.BASE_URL}breakout-dqn.onnx`

export type Decideur = (observation: Float32Array) => Promise<number>

let sessionPromise: Promise<ort.InferenceSession> | null = null

async function creerSession(octets: Uint8Array): Promise<ort.InferenceSession> {
  return ort.InferenceSession.create(octets, { executionProviders: ['wasm'] })
}

function chargerSessionParDefaut(): Promise<ort.InferenceSession> {
  sessionPromise ??= (async () => {
    const reponse = await fetch(CHEMIN_MODELE_PYTHON)
    if (!reponse.ok) {
      throw new Error(`modèle introuvable (${CHEMIN_MODELE_PYTHON}). Lancez « mise run tp24:train » pour le produire.`)
    }
    return creerSession(new Uint8Array(await reponse.arrayBuffer()))
  })()
  sessionPromise.catch(() => {
    sessionPromise = null
  })
  return sessionPromise
}

/**
 * Charge un modèle ONNX et renvoie une fonction qui choisit l'action (glouton).
 * Sans octets, charge le modèle produit par TP24/train.py ; sinon utilise le fichier fourni.
 */
export async function chargerModelePython(octets?: Uint8Array): Promise<Decideur> {
  const session = octets ? await creerSession(octets) : await chargerSessionParDefaut()
  if (!session.inputNames.includes('observation') || !session.outputNames.includes('q')) {
    throw new Error(`modèle incompatible : entrée « observation » et sortie « q » attendues (lues : ${session.inputNames.join(', ')} → ${session.outputNames.join(', ')}).`)
  }
  return async (observation) => {
    const entree = new ort.Tensor('float32', observation, [1, observation.length])
    const sortie = await session.run({ observation: entree })
    const q = sortie.q.data as Float32Array
    let meilleure = 0
    for (let i = 1; i < q.length; i++) {
      if (q[i] > q[meilleure]) meilleure = i
    }
    return meilleure
  }
}
