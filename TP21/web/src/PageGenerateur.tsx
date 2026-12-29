import { useEffect, useRef, useState } from 'react'
import { BORNE_BRUIT, DIMENSION_BRUIT, generer, tirerBruit } from './generateur.ts'
import { dessinerImage } from './rendu.ts'

const TAILLE_IMAGE_PRINCIPALE = 280
const COTE_CARTE = 9
const TAILLE_CARTE = 360

/** Valeur du bruit (z) associée au centre de la cellule (colonne `c`, ligne `r`) de la carte. */
function bruitDeCellule(c: number, r: number): [number, number] {
  const pas = (2 * BORNE_BRUIT) / COTE_CARTE
  return [-BORNE_BRUIT + (c + 0.5) * pas, BORNE_BRUIT - (r + 0.5) * pas]
}

export default function PageGenerateur() {
  const [bruit, setBruit] = useState<[number, number]>([0, 0])
  const [erreur, setErreur] = useState<string | null>(null)
  const canvasPrincipal = useRef<HTMLCanvasElement>(null)
  const canvasCarte = useRef<HTMLCanvasElement>(null)
  const [pixelsCarte, setPixelsCarte] = useState<Float32Array | null>(null)
  const [pixelsPrincipale, setPixelsPrincipale] = useState<Float32Array | null>(null)

  // Image principale : générée à partir du bruit courant.
  useEffect(() => {
    let annule = false
    generer(new Float32Array(bruit))
      .then((pixels) => {
        if (!annule) {
          setPixelsPrincipale(pixels)
          setErreur(null)
        }
      })
      .catch((e: unknown) => {
        if (!annule) setErreur(e instanceof Error ? e.message : String(e))
      })
    return () => {
      annule = true
    }
  }, [bruit])

  // Carte latente : 81 images générées en un seul lot, aux centres des cellules.
  useEffect(() => {
    let annule = false
    const bruits = new Float32Array(COTE_CARTE * COTE_CARTE * DIMENSION_BRUIT)
    for (let r = 0; r < COTE_CARTE; r++) {
      for (let c = 0; c < COTE_CARTE; c++) {
        const [z1, z2] = bruitDeCellule(c, r)
        const k = (r * COTE_CARTE + c) * DIMENSION_BRUIT
        bruits[k] = z1
        bruits[k + 1] = z2
      }
    }
    generer(bruits)
      .then((pixels) => {
        if (!annule) setPixelsCarte(pixels)
      })
      .catch((e: unknown) => {
        if (!annule) setErreur(e instanceof Error ? e.message : String(e))
      })
    return () => {
      annule = true
    }
  }, [])

  // Dessin de l'image principale.
  useEffect(() => {
    const canvas = canvasPrincipal.current
    if (!canvas || !pixelsPrincipale) return
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    dessinerImage(ctx, pixelsPrincipale, 0, 0, canvas.width)
  }, [pixelsPrincipale])

  // Dessin de la carte latente (chaque case montre l'image générée pour son bruit).
  useEffect(() => {
    const canvas = canvasCarte.current
    if (!canvas || !pixelsCarte) return
    const ctx = canvas.getContext('2d')!
    const cote = TAILLE_CARTE / COTE_CARTE
    const taille = 28 * 28
    for (let r = 0; r < COTE_CARTE; r++) {
      for (let c = 0; c < COTE_CARTE; c++) {
        const k = r * COTE_CARTE + c
        dessinerImage(ctx, pixelsCarte.subarray(k * taille, (k + 1) * taille), c * cote, r * cote, cote)
      }
    }
  }, [pixelsCarte])

  // Repère du bruit courant sur la carte.
  const xMarqueur = ((bruit[0] + BORNE_BRUIT) / (2 * BORNE_BRUIT)) * TAILLE_CARTE
  const yMarqueur = ((BORNE_BRUIT - bruit[1]) / (2 * BORNE_BRUIT)) * TAILLE_CARTE

  function cliquerCarte(evenement: React.MouseEvent<HTMLCanvasElement>) {
    const rect = evenement.currentTarget.getBoundingClientRect()
    const c = Math.min(COTE_CARTE - 1, Math.floor(((evenement.clientX - rect.left) / rect.width) * COTE_CARTE))
    const r = Math.min(COTE_CARTE - 1, Math.floor(((evenement.clientY - rect.top) / rect.height) * COTE_CARTE))
    setBruit(bruitDeCellule(c, r))
  }

  return (
    <section className="page page-generateur">
      <h2>Générer un chiffre à partir d'un bruit</h2>
      <p className="intro">
        Le générateur transforme un bruit aléatoire de dimension {DIMENSION_BRUIT} en une image 28×28.
        Déplacez les curseurs ou cliquez sur la carte pour explorer l'espace latent.
      </p>

      {erreur && <p className="erreur">Erreur : {erreur}</p>}

      <div className="generateur-disposition">
        <div className="colonne-image">
          <canvas
            ref={canvasPrincipal}
            width={TAILLE_IMAGE_PRINCIPALE}
            height={TAILLE_IMAGE_PRINCIPALE}
            className="image-principale"
            aria-label="Image générée à partir du bruit courant"
          />
          <p className="valeurs">
            bruit = ({bruit[0].toFixed(2)} ; {bruit[1].toFixed(2)})
          </p>

          {([0, 1] as const).map((i) => (
            <label key={i} className="curseur">
              z{i + 1}
              <input
                type="range"
                min={-BORNE_BRUIT}
                max={BORNE_BRUIT}
                step={0.01}
                value={bruit[i]}
                onChange={(e) => {
                  const valeur = Number(e.target.value)
                  setBruit((ancien) => (i === 0 ? [valeur, ancien[1]] : [ancien[0], valeur]))
                }}
              />
            </label>
          ))}

          <button type="button" onClick={() => setBruit([...tirerBruit(1)] as [number, number])}>
            Tirer un nouveau bruit
          </button>
        </div>

        <div className="colonne-carte">
          <div className="carte-conteneur" style={{ width: TAILLE_CARTE, height: TAILLE_CARTE }}>
            <canvas
              ref={canvasCarte}
              width={TAILLE_CARTE}
              height={TAILLE_CARTE}
              className="carte-latente"
              onClick={cliquerCarte}
              aria-label="Carte de l'espace latent : cliquez pour choisir un bruit"
            />
            <div className="marqueur" style={{ left: xMarqueur, top: yMarqueur }} />
          </div>
          <p className="legende">
            Chaque case correspond à un bruit (z1 horizontal, z2 vertical). Les cases voisines donnent des
            chiffres proches : c'est ce qu'apprend le générateur.
          </p>
        </div>
      </div>
    </section>
  )
}
