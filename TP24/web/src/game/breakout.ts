export const LARGEUR = 480
export const HAUTEUR = 360
export const RAYON_BALLE = 6
export const VITESSE_BALLE = 5
export const LARGEUR_RAQUETTE = 80
export const HAUTEUR_RAQUETTE = 10
export const LIGNES = 5
export const COLONNES = 8
export const LARGEUR_BRIQUE = 48
export const HAUTEUR_BRIQUE = 16
export const MAX_PAS = 8000
// L'agent choisit une action puis la garde pendant ce nombre de pas de jeu (comme à l'entraînement).
export const REPETITION_ACTION = 4

// Actions : 0 = gauche, 1 = immobile, 2 = droite.
export const NB_ACTIONS = 3
// 5 caractéristiques (raquette, balle, vitesse) puis une valeur 0/1 par brique.
export const TAILLE_OBSERVATION = 5 + LIGNES * COLONNES

const NB_BRIQUES = LIGNES * COLONNES
const ESPACEMENT_BRIQUE = 4
const X_BRIQUES = (LARGEUR - (COLONNES * (LARGEUR_BRIQUE + ESPACEMENT_BRIQUE) - ESPACEMENT_BRIQUE)) / 2
const Y_BRIQUES = 40
export const Y_RAQUETTE = HAUTEUR - 24
const VITESSE_RAQUETTE = 7
const ANGLE_MAX_RAQUETTE = Math.PI / 3
const Y_BALLE_DEPART = Y_BRIQUES + LIGNES * (HAUTEUR_BRIQUE + ESPACEMENT_BRIQUE) + 40

const RECOMPENSE_BRIQUE = 1
const RECOMPENSE_PERTE_BALLE = -1
const RECOMPENSE_VICTOIRE = 5

export type ResultatPas = {
  recompense: number
  termine: boolean
}

const borner = (valeur: number, min: number, max: number) => Math.min(max, Math.max(min, valeur))

export function rectangleBrique(index: number): { x: number; y: number } {
  const ligne = Math.floor(index / COLONNES)
  const colonne = index % COLONNES
  return {
    x: X_BRIQUES + colonne * (LARGEUR_BRIQUE + ESPACEMENT_BRIQUE),
    y: Y_BRIQUES + ligne * (HAUTEUR_BRIQUE + ESPACEMENT_BRIQUE),
  }
}

/** Casse-briques déterministe à chaque pas, sans dépendance au DOM. */
export class Breakout {
  raquette = 0
  balleX = 0
  balleY = 0
  vitesseX = 0
  vitesseY = 0
  briques = new Uint8Array(NB_BRIQUES)
  pas = 0
  briquesDetruites = 0
  termine = false

  constructor() {
    this.reinitialiser()
  }

  reinitialiser(): void {
    const angle = (Math.random() * 2 - 1) * (Math.PI / 4)
    this.raquette = (LARGEUR - LARGEUR_RAQUETTE) / 2
    this.balleX = LARGEUR / 2
    this.balleY = Y_BALLE_DEPART
    this.vitesseX = VITESSE_BALLE * Math.sin(angle)
    this.vitesseY = VITESSE_BALLE * Math.cos(angle)
    this.briques.fill(1)
    this.pas = 0
    this.briquesDetruites = 0
    this.termine = false
  }

  /** Action : 0 = gauche, 1 = immobile, 2 = droite. */
  jouer(action: number): ResultatPas {
    if (this.termine) throw new Error('Partie terminée : appelez reinitialiser() avant de jouer.')

    const direction = action === 0 ? -1 : action === 2 ? 1 : 0
    this.raquette = borner(this.raquette + direction * VITESSE_RAQUETTE, 0, LARGEUR - LARGEUR_RAQUETTE)

    const yPrecedent = this.balleY
    this.balleX += this.vitesseX
    this.balleY += this.vitesseY
    this.rebondirSurMurs()

    let recompense = this.toucherBrique(yPrecedent)
    this.rebondirSurRaquette()
    this.pas++

    if (this.balleY - RAYON_BALLE > HAUTEUR) {
      recompense += RECOMPENSE_PERTE_BALLE
      this.termine = true
    } else if (this.briquesDetruites === NB_BRIQUES) {
      recompense += RECOMPENSE_VICTOIRE
      this.termine = true
    } else if (this.pas >= MAX_PAS) {
      this.termine = true
    }
    return { recompense, termine: this.termine }
  }

  /** Vecteur normalisé dans [-1, 1] environ, lu par le réseau de neurones. */
  observation(): Float32Array {
    const obs = new Float32Array(TAILLE_OBSERVATION)
    obs[0] = this.raquette / (LARGEUR - LARGEUR_RAQUETTE)
    obs[1] = this.balleX / LARGEUR
    obs[2] = this.balleY / HAUTEUR
    obs[3] = this.vitesseX / VITESSE_BALLE
    obs[4] = this.vitesseY / VITESSE_BALLE
    obs.set(this.briques, 5)
    return obs
  }

  private rebondirSurMurs(): void {
    if (this.balleX - RAYON_BALLE < 0) {
      this.balleX = RAYON_BALLE
      this.vitesseX = -this.vitesseX
    } else if (this.balleX + RAYON_BALLE > LARGEUR) {
      this.balleX = LARGEUR - RAYON_BALLE
      this.vitesseX = -this.vitesseX
    }
    if (this.balleY - RAYON_BALLE < 0) {
      this.balleY = RAYON_BALLE
      this.vitesseY = -this.vitesseY
    }
  }

  private rebondirSurRaquette(): void {
    const basBalle = this.balleY + RAYON_BALLE
    const touche =
      this.vitesseY > 0 &&
      basBalle >= Y_RAQUETTE &&
      basBalle <= Y_RAQUETTE + HAUTEUR_RAQUETTE + VITESSE_BALLE &&
      this.balleX >= this.raquette - RAYON_BALLE &&
      this.balleX <= this.raquette + LARGEUR_RAQUETTE + RAYON_BALLE
    if (!touche) return

    // Le point d'impact décide de l'angle de rebond ; la vitesse reste constante.
    const centre = this.raquette + LARGEUR_RAQUETTE / 2
    const decalage = borner((this.balleX - centre) / (LARGEUR_RAQUETTE / 2), -1, 1)
    const angle = decalage * ANGLE_MAX_RAQUETTE
    this.vitesseX = VITESSE_BALLE * Math.sin(angle)
    this.vitesseY = -VITESSE_BALLE * Math.cos(angle)
    this.balleY = Y_RAQUETTE - RAYON_BALLE
  }

  private toucherBrique(yPrecedent: number): number {
    for (let index = 0; index < NB_BRIQUES; index++) {
      if (this.briques[index] === 0) continue
      const { x, y } = rectangleBrique(index)
      const procheX = borner(this.balleX, x, x + LARGEUR_BRIQUE)
      const procheY = borner(this.balleY, y, y + HAUTEUR_BRIQUE)
      const dx = this.balleX - procheX
      const dy = this.balleY - procheY
      if (dx * dx + dy * dy > RAYON_BALLE * RAYON_BALLE) continue

      this.briques[index] = 0
      this.briquesDetruites++
      // Si la balle venait du dessus ou du dessous, on inverse la composante verticale.
      const deDessusOuDessous = yPrecedent + RAYON_BALLE <= y || yPrecedent - RAYON_BALLE >= y + HAUTEUR_BRIQUE
      if (deDessusOuDessous) {
        this.vitesseY = -this.vitesseY
      } else {
        this.vitesseX = -this.vitesseX
      }
      return RECOMPENSE_BRIQUE
    }
    return 0
  }
}
