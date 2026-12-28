export const DIMENSION_IMAGE = 28

export type Grille = {
  taille: number
  borne: number
  dimension: number
  pixels: Uint8Array
}

export type Latente = { z1: number; z2: number }

export async function chargerGrille(dossier: string): Promise<Grille> {
  const [meta, buffer] = await Promise.all([
    fetch(`${dossier}grille.json`).then((response) => {
      if (!response.ok) throw new Error(`grille.json : HTTP ${response.status}`)
      return response.json() as Promise<{ taille: number; borne: number; dimension: number }>
    }),
    fetch(`${dossier}grille.bin`).then((response) => {
      if (!response.ok) throw new Error(`grille.bin : HTTP ${response.status}`)
      return response.arrayBuffer()
    }),
  ])
  const attendu = meta.taille * meta.taille * meta.dimension * meta.dimension
  if (buffer.byteLength !== attendu) {
    throw new Error(`La grille contient ${buffer.byteLength} octets au lieu de ${attendu}.`)
  }
  return { ...meta, pixels: new Uint8Array(buffer) }
}

// Le plan couvre [-borne, borne]² ; le haut de l'écran correspond à z2 = borne.
export function latentePourPointeur(x: number, y: number, borne: number): Latente {
  return {
    z1: -borne + x * 2 * borne,
    z2: borne - y * 2 * borne,
  }
}

// Dessine les images de la grille côte à côte, sans interpolation.
export function dessinerGrille(canvas: HTMLCanvasElement, grille: Grille) {
  const context = canvas.getContext('2d')
  if (!context) return
  const cote = grille.taille * grille.dimension
  const image = context.createImageData(cote, cote)
  for (let py = 0; py < cote; py++) {
    const ligne = Math.floor(py / grille.dimension)
    const yImage = py % grille.dimension
    for (let px = 0; px < cote; px++) {
      const colonne = Math.floor(px / grille.dimension)
      const xImage = px % grille.dimension
      const index = ligne * grille.taille + colonne
      const valeur = grille.pixels[index * grille.dimension * grille.dimension + yImage * grille.dimension + xImage]
      const position = 4 * (py * cote + px)
      image.data[position] = valeur
      image.data[position + 1] = valeur
      image.data[position + 2] = valeur
      image.data[position + 3] = 255
    }
  }
  canvas.width = cote
  canvas.height = cote
  context.putImageData(image, 0, 0)
}
