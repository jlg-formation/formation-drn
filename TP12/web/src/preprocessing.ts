export const TAILLE_ENTREE = 32
export const CLASSES = ['avion', 'automobile', 'oiseau', 'chat', 'cerf', 'chien', 'grenouille', 'cheval', 'bateau', 'camion']

// Mêmes statistiques que dans train.py.
const MOYENNE = [0.4914, 0.4822, 0.4465]
const ECART_TYPE = [0.247, 0.2435, 0.2616]

// Met une image quelconque au format d'entrée du réseau : recadrage carré centré,
// mise à 32×32 pixels, puis tenseur RVB (3×32×32) normalisé comme pendant l'entraînement.
export function preparerImage(image: HTMLImageElement): Float32Array {
  const cote = Math.min(image.naturalWidth, image.naturalHeight)
  const sx = (image.naturalWidth - cote) / 2
  const sy = (image.naturalHeight - cote) / 2

  const canvas = document.createElement('canvas')
  canvas.width = TAILLE_ENTREE
  canvas.height = TAILLE_ENTREE
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('Canvas 2D indisponible.')
  context.imageSmoothingQuality = 'high'
  // Les zones transparentes deviennent noires.
  context.fillStyle = '#000'
  context.fillRect(0, 0, TAILLE_ENTREE, TAILLE_ENTREE)
  context.drawImage(image, sx, sy, cote, cote, 0, 0, TAILLE_ENTREE, TAILLE_ENTREE)
  const pixels = context.getImageData(0, 0, TAILLE_ENTREE, TAILLE_ENTREE).data

  const surface = TAILLE_ENTREE * TAILLE_ENTREE
  const entree = new Float32Array(3 * surface)
  for (let i = 0; i < surface; i++) {
    for (let canal = 0; canal < 3; canal++) {
      entree[canal * surface + i] = (pixels[i * 4 + canal] / 255 - MOYENNE[canal]) / ECART_TYPE[canal]
    }
  }
  return entree
}
