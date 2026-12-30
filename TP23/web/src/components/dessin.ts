import { DEMI_LONGUEUR_BALAI, LIMITE_X, LONGUEUR_MAX } from '../rl/cartpole'

export const LARGEUR_SCENE = 560
export const HAUTEUR_SCENE = 260
export const LARGEUR_COURBE = 560
export const HAUTEUR_COURBE = 150

const SOL_Y = 200
const MARGE = 40
const FENETRE_MOYENNE = 20

export type Affichage = {
  x: number
  theta: number
  q?: [number, number]
  action?: number
}

// Le monde va de -LIMITE_X à +LIMITE_X ; la scène est dessinée à l'échelle.
export function dessinerScene(ctx: CanvasRenderingContext2D, affichage: Affichage | undefined): void {
  const largeur = LARGEUR_SCENE
  const echelle = (largeur - 2 * MARGE) / (2 * LIMITE_X)
  const versPixel = (x: number) => largeur / 2 + x * echelle

  ctx.clearRect(0, 0, largeur, HAUTEUR_SCENE)
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, largeur, HAUTEUR_SCENE)

  // Limites du rail : si le chariot les franchit, l'épisode se termine.
  ctx.setLineDash([6, 6])
  ctx.strokeStyle = '#dc2626'
  ctx.lineWidth = 1
  for (const bord of [-LIMITE_X, LIMITE_X]) {
    ctx.beginPath()
    ctx.moveTo(versPixel(bord), 20)
    ctx.lineTo(versPixel(bord), SOL_Y + 20)
    ctx.stroke()
  }
  ctx.setLineDash([])

  ctx.strokeStyle = '#9ca3af'
  ctx.lineWidth = 4
  ctx.beginPath()
  ctx.moveTo(MARGE, SOL_Y + 14)
  ctx.lineTo(largeur - MARGE, SOL_Y + 14)
  ctx.stroke()

  if (!affichage) return
  const cx = versPixel(affichage.x)
  const hauteurChariot = 28
  const largeurChariot = 56
  const yHaut = SOL_Y - 14 - hauteurChariot

  // Le balai part de l'axe du chariot ; sa longueur visuelle est sa longueur physique (2 × demi-longueur).
  const longueurBalai = 2 * DEMI_LONGUEUR_BALAI * echelle
  const sommetX = cx + longueurBalai * Math.sin(affichage.theta)
  const sommetY = yHaut - longueurBalai * Math.cos(affichage.theta)
  ctx.strokeStyle = '#f97316'
  ctx.lineWidth = 7
  ctx.lineCap = 'round'
  ctx.beginPath()
  ctx.moveTo(cx, yHaut)
  ctx.lineTo(sommetX, sommetY)
  ctx.stroke()
  ctx.fillStyle = '#c2410c'
  ctx.beginPath()
  ctx.arc(sommetX, sommetY, 6, 0, Math.PI * 2)
  ctx.fill()

  ctx.fillStyle = '#2563eb'
  ctx.fillRect(cx - largeurChariot / 2, yHaut, largeurChariot, hauteurChariot)
  ctx.fillStyle = '#1f2937'
  for (const dx of [-largeurChariot / 3, largeurChariot / 3]) {
    ctx.beginPath()
    ctx.arc(cx + dx, SOL_Y - 14, 6, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.fillStyle = '#ffffff'
  ctx.beginPath()
  ctx.arc(cx, yHaut + hauteurChariot / 2, 3, 0, Math.PI * 2)
  ctx.fill()

  // Flèche de la dernière poussée (action de l'agent, ou poussée manuelle).
  if (affichage.action !== undefined) {
    const direction = affichage.action === 1 ? 1 : -1
    const yFleche = SOL_Y + 36
    ctx.strokeStyle = '#16a34a'
    ctx.fillStyle = '#16a34a'
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.moveTo(cx - direction * 22, yFleche)
    ctx.lineTo(cx + direction * 26, yFleche)
    ctx.stroke()
    ctx.beginPath()
    ctx.moveTo(cx + direction * 34, yFleche)
    ctx.lineTo(cx + direction * 20, yFleche - 7)
    ctx.lineTo(cx + direction * 20, yFleche + 7)
    ctx.closePath()
    ctx.fill()
  }

  if (affichage.q) {
    const [gauche, droite] = affichage.q
    ctx.fillStyle = '#374151'
    ctx.font = '13px system-ui, sans-serif'
    ctx.textAlign = 'left'
    ctx.fillText(`Q(gauche) = ${gauche.toFixed(2)}`, 12, HAUTEUR_SCENE - 26)
    ctx.fillText(`Q(droite) = ${droite.toFixed(2)}`, 12, HAUTEUR_SCENE - 10)
  }
}

// Courbe de la durée de chaque épisode (ligne claire) et sa moyenne glissante (ligne épaisse).
export function dessinerCourbe(ctx: CanvasRenderingContext2D, longueurs: number[], couleur: string): void {
  const marge = 28
  const largeur = LARGEUR_COURBE - marge - 8
  const hauteur = HAUTEUR_COURBE - 24
  const yPixel = (valeur: number) => 12 + hauteur - (valeur / LONGUEUR_MAX) * hauteur
  const pointsParEpisode = Math.max(longueurs.length, 100)
  const xPixel = (i: number) => marge + (i / (pointsParEpisode - 1)) * largeur

  ctx.clearRect(0, 0, LARGEUR_COURBE, HAUTEUR_COURBE)
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, LARGEUR_COURBE, HAUTEUR_COURBE)

  ctx.strokeStyle = '#e5e7eb'
  ctx.lineWidth = 1
  ctx.fillStyle = '#6b7280'
  ctx.font = '11px system-ui, sans-serif'
  ctx.textAlign = 'right'
  for (const valeur of [0, 250, LONGUEUR_MAX]) {
    ctx.beginPath()
    ctx.moveTo(marge, yPixel(valeur))
    ctx.lineTo(marge + largeur, yPixel(valeur))
    ctx.stroke()
    ctx.fillText(String(valeur), marge - 4, yPixel(valeur) + 4)
  }
  ctx.textAlign = 'left'
  ctx.fillText('épisodes →', marge, HAUTEUR_COURBE - 4)

  if (longueurs.length === 0) return

  ctx.strokeStyle = `${couleur}55`
  ctx.lineWidth = 1
  ctx.beginPath()
  longueurs.forEach((longueur, i) => {
    if (i === 0) ctx.moveTo(xPixel(i), yPixel(longueur))
    else ctx.lineTo(xPixel(i), yPixel(longueur))
  })
  ctx.stroke()

  ctx.strokeStyle = couleur
  ctx.lineWidth = 2.5
  ctx.beginPath()
  let somme = 0
  longueurs.forEach((longueur, i) => {
    somme += longueur
    if (i >= FENETRE_MOYENNE) somme -= longueurs[i - FENETRE_MOYENNE]
    const n = Math.min(i + 1, FENETRE_MOYENNE)
    if (i === 0) ctx.moveTo(xPixel(i), yPixel(somme / n))
    else ctx.lineTo(xPixel(i), yPixel(somme / n))
  })
  ctx.stroke()
}

export function moyenneRecente(longueurs: number[]): number {
  const recents = longueurs.slice(-FENETRE_MOYENNE)
  if (recents.length === 0) return 0
  return recents.reduce((somme, v) => somme + v, 0) / recents.length
}
