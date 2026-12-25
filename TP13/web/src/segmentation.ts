import * as ort from 'onnxruntime-web'

export const TAILLE = 64
export const NB_PIXELS = TAILLE * TAILLE
export const TAILLE_CHIFFRE = 28

// Ordre identique à CLASSES_MASQUE dans TP13/train.py : 0 = fond, k = chiffre k-1.
export const CLASSES = ['fond', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
export const COULEURS = [
  '#1f2a27',
  '#e63946',
  '#f4a261',
  '#e9c46a',
  '#2a9d8f',
  '#457b9d',
  '#9b5de5',
  '#f15bb5',
  '#00bbf9',
  '#8ac926',
  '#ffffff',
]

export type Scene = { image: Uint8Array; masque: Uint8Array }
export type Chiffres = { octets: Uint8Array; labels: number[] }
export type Metriques = { pixelAcc: number; iou: (number | null)[]; mIoU: number }

type DonneesScenes = { scenes: { image: number[]; masque: number[] }[] }

export function sceneDepuisJson(donnees: DonneesScenes): Scene[] {
  return donnees.scenes.map((scene) => ({
    image: Uint8Array.from(scene.image),
    masque: Uint8Array.from(scene.masque),
  }))
}

// Même règle que generer_images() dans train.py : 1 à 3 chiffres, position libre,
// un pixel de chiffre (> 0,5 après normalisation) écrase l'image et le masque.
export function genererScene(chiffres: Chiffres): Scene {
  const image = new Uint8Array(NB_PIXELS)
  const masque = new Uint8Array(NB_PIXELS)
  const tailleAleatoire = TAILLE - TAILLE_CHIFFRE + 1
  const nombre = 1 + Math.floor(Math.random() * 3)
  for (let k = 0; k < nombre; k++) {
    const index = Math.floor(Math.random() * chiffres.labels.length)
    const y0 = Math.floor(Math.random() * tailleAleatoire)
    const x0 = Math.floor(Math.random() * tailleAleatoire)
    const debut = index * TAILLE_CHIFFRE * TAILLE_CHIFFRE
    for (let dy = 0; dy < TAILLE_CHIFFRE; dy++) {
      for (let dx = 0; dx < TAILLE_CHIFFRE; dx++) {
        const valeur = chiffres.octets[debut + dy * TAILLE_CHIFFRE + dx]
        if (valeur > 127.5) {
          const pixel = (y0 + dy) * TAILLE + x0 + dx
          image[pixel] = valeur
          masque[pixel] = chiffres.labels[index] + 1
        }
      }
    }
  }
  return { image, masque }
}

export async function predire(session: ort.InferenceSession, image: Uint8Array): Promise<Uint8Array> {
  const entree = new Float32Array(NB_PIXELS)
  for (let p = 0; p < NB_PIXELS; p++) entree[p] = image[p] / 255
  const tenseur = new ort.Tensor('float32', entree, [1, 1, TAILLE, TAILLE])
  const resultats = await session.run({ image: tenseur })
  const logits = resultats.masque?.data
  if (!(logits instanceof Float32Array) || logits.length !== CLASSES.length * NB_PIXELS) {
    throw new Error(`La sortie du modèle ne contient pas ${CLASSES.length} scores par pixel.`)
  }
  // Sortie (1, classes, H, W) aplatie : le score de la classe c du pixel p est à c * NB_PIXELS + p.
  const predite = new Uint8Array(NB_PIXELS)
  for (let p = 0; p < NB_PIXELS; p++) {
    let meilleure = 0
    for (let c = 1; c < CLASSES.length; c++) {
      if (logits[c * NB_PIXELS + p] > logits[meilleure * NB_PIXELS + p]) meilleure = c
    }
    predite[p] = meilleure
  }
  return predite
}

// IoU = intersection / union, calculé classe par classe. Une classe absente du masque réel
// ET de la prédiction n'a pas d'IoU défini : elle est exclue de la moyenne (null).
export function calculerMetriques(verite: Uint8Array, predite: Uint8Array): Metriques {
  const nbClasses = CLASSES.length
  const intersection = Array.from<number>({ length: nbClasses }).fill(0)
  const reelle = Array.from<number>({ length: nbClasses }).fill(0)
  const estimee = Array.from<number>({ length: nbClasses }).fill(0)
  let bonsPixels = 0
  for (let p = 0; p < NB_PIXELS; p++) {
    reelle[verite[p]]++
    estimee[predite[p]]++
    if (verite[p] === predite[p]) {
      bonsPixels++
      intersection[verite[p]]++
    }
  }
  const iou = CLASSES.map((_, c) => {
    const union = reelle[c] + estimee[c] - intersection[c]
    return union > 0 ? intersection[c] / union : null
  })
  const valides = iou.filter((valeur): valeur is number => valeur !== null)
  const mIoU = valides.length > 0 ? valides.reduce((somme, valeur) => somme + valeur, 0) / valides.length : 0
  return { pixelAcc: bonsPixels / NB_PIXELS, iou, mIoU }
}

function rgbDepuisHex(hex: string): [number, number, number] {
  const valeur = parseInt(hex.slice(1), 16)
  return [(valeur >> 16) & 255, (valeur >> 8) & 255, valeur & 255]
}

const PALETTE = COULEURS.map(rgbDepuisHex)

export function rgbaImage(image: Uint8Array): Uint8ClampedArray<ArrayBuffer> {
  const sortie = new Uint8ClampedArray(NB_PIXELS * 4)
  for (let p = 0; p < NB_PIXELS; p++) {
    sortie.set([image[p], image[p], image[p], 255], p * 4)
  }
  return sortie
}

export function rgbaMasque(masque: Uint8Array): Uint8ClampedArray<ArrayBuffer> {
  const sortie = new Uint8ClampedArray(NB_PIXELS * 4)
  for (let p = 0; p < NB_PIXELS; p++) {
    sortie.set([...PALETTE[masque[p]], 255], p * 4)
  }
  return sortie
}

// Masque prédit affiché par-dessus l'image : les classes colorées, le fond laissé en gris.
export function rgbaSuperposition(image: Uint8Array, predite: Uint8Array): Uint8ClampedArray<ArrayBuffer> {
  const sortie = new Uint8ClampedArray(NB_PIXELS * 4)
  for (let p = 0; p < NB_PIXELS; p++) {
    const gris = image[p]
    const couleur = PALETTE[predite[p]]
    const [r, g, b] = predite[p] === 0 ? [gris, gris, gris] : couleur.map((c) => 0.6 * c + 0.4 * gris)
    sortie.set([r, g, b, 255], p * 4)
  }
  return sortie
}

// Pixels bien classés en gris sombre, pixels mal classés en rouge.
export function rgbaErreurs(verite: Uint8Array, predite: Uint8Array): Uint8ClampedArray<ArrayBuffer> {
  const sortie = new Uint8ClampedArray(NB_PIXELS * 4)
  for (let p = 0; p < NB_PIXELS; p++) {
    const [r, g, b] = verite[p] === predite[p] ? [44, 54, 50] : [230, 57, 70]
    sortie.set([r, g, b, 255], p * 4)
  }
  return sortie
}
