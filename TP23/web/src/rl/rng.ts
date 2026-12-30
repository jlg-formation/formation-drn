// Générateur pseudo-aléatoire mulberry32 : même graine, même suite de nombres.
export class Rng {
  private etat: number

  constructor(graine: number) {
    this.etat = graine >>> 0
  }

  suivant(): number {
    this.etat = (this.etat + 0x6d2b79f5) >>> 0
    let t = this.etat
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }

  entier(borne: number): number {
    return Math.floor(this.suivant() * borne)
  }
}
