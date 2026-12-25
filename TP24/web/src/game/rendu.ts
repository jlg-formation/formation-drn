import {
  COLONNES,
  HAUTEUR,
  HAUTEUR_BRIQUE,
  HAUTEUR_RAQUETTE,
  LARGEUR,
  LARGEUR_BRIQUE,
  LARGEUR_RAQUETTE,
  LIGNES,
  RAYON_BALLE,
  Y_RAQUETTE,
  rectangleBrique,
  type Breakout,
} from './breakout'

const COULEURS_LIGNES = ['#e76f51', '#f4a261', '#e9c46a', '#2a9d8f', '#457b9d'].slice(0, LIGNES)

/** Dessine l'état courant d'une partie. Le canvas doit faire LARGEUR x HAUTEUR pixels. */
export function dessiner(ctx: CanvasRenderingContext2D, partie: Breakout): void {
  ctx.fillStyle = '#0f172a'
  ctx.fillRect(0, 0, LARGEUR, HAUTEUR)

  for (let index = 0; index < partie.briques.length; index++) {
    if (partie.briques[index] === 0) continue
    const { x, y } = rectangleBrique(index)
    ctx.fillStyle = COULEURS_LIGNES[Math.floor(index / COLONNES)]
    ctx.fillRect(x, y, LARGEUR_BRIQUE, HAUTEUR_BRIQUE)
  }

  ctx.fillStyle = '#e2e8f0'
  ctx.fillRect(partie.raquette, Y_RAQUETTE, LARGEUR_RAQUETTE, HAUTEUR_RAQUETTE)

  ctx.beginPath()
  ctx.arc(partie.balleX, partie.balleY, RAYON_BALLE, 0, Math.PI * 2)
  ctx.fillStyle = '#fde68a'
  ctx.fill()
}
