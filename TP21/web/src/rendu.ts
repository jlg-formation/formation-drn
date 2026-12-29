import { TAILLE_IMAGE } from './generateur.ts'

/**
 * Dessine une image 28×28 (pixels dans [0, 1]) dans un carré de `cote` pixels,
 * en gardant les pixels nets (pas de flou d'interpolation).
 */
export function dessinerImage(
  ctx: CanvasRenderingContext2D,
  pixels: Float32Array,
  x: number,
  y: number,
  cote: number,
) {
  const tampon = document.createElement('canvas')
  tampon.width = TAILLE_IMAGE
  tampon.height = TAILLE_IMAGE
  const ctxTampon = tampon.getContext('2d')!
  const donnees = ctxTampon.createImageData(TAILLE_IMAGE, TAILLE_IMAGE)
  for (let i = 0; i < TAILLE_IMAGE * TAILLE_IMAGE; i++) {
    const niveau = Math.round(Math.min(1, Math.max(0, pixels[i])) * 255)
    donnees.data[4 * i] = niveau
    donnees.data[4 * i + 1] = niveau
    donnees.data[4 * i + 2] = niveau
    donnees.data[4 * i + 3] = 255
  }
  ctxTampon.putImageData(donnees, 0, 0)

  ctx.imageSmoothingEnabled = false
  ctx.drawImage(tampon, x, y, cote, cote)
}
