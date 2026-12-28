export const TAILLE = 28

export type Echantillons = { etiquettes: number[]; pixels: Uint8Array }

// Box-Muller : une variable N(0, 1) à partir de deux tirages uniformes.
function gaussienne(): number {
  const u = 1 - Math.random()
  const v = Math.random()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

// Le champ de bruit est tiré une fois, puis mis à l'échelle par sigma :
// déplacer le curseur change l'intensité sans changer le motif du bruit.
export function champBruit(): Float32Array {
  return Float32Array.from({ length: TAILLE * TAILLE }, () => gaussienne())
}

export function bruiter(propre: Float32Array, champ: Float32Array, sigma: number): Float32Array {
  return Float32Array.from(propre, (x, i) => Math.min(1, Math.max(0, x + sigma * champ[i])))
}

export function psnr(reference: Float32Array, image: Float32Array): number {
  let erreur = 0
  for (let i = 0; i < reference.length; i++) {
    const difference = reference[i] - image[i]
    erreur += difference * difference
  }
  const mse = erreur / reference.length
  return mse === 0 ? Infinity : 10 * Math.log10(1 / mse)
}
