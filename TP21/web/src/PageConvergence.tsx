import { useEffect, useState } from 'react'

interface Epoque {
  numero: number
  perte_discriminateur: number | null
  perte_generateur: number | null
}

interface Pertes {
  epoques: Epoque[]
}

const LARGEUR = 560
const HAUTEUR = 240
const MARGE = 36

/** Trace les deux pertes en fonction de l'époque ; les époques sans valeur (époque 0) sont ignorées. */
function CourbePertes({ epoques, courante }: { epoques: Epoque[]; courante: number }) {
  const points = epoques.filter((e) => e.perte_discriminateur !== null && e.perte_generateur !== null)
  if (points.length < 2) return null

  const max = Math.max(...points.flatMap((e) => [e.perte_discriminateur!, e.perte_generateur!]))
  const xDe = (numero: number) => MARGE + ((numero - points[0].numero) / (points[points.length - 1].numero - points[0].numero)) * (LARGEUR - 2 * MARGE)
  const yDe = (valeur: number) => HAUTEUR - MARGE - (valeur / max) * (HAUTEUR - 2 * MARGE)
  const ligne = (cle: 'perte_discriminateur' | 'perte_generateur') =>
    points.map((e) => `${xDe(e.numero)},${yDe(e[cle]!)}`).join(' ')

  return (
    <svg viewBox={`0 0 ${LARGEUR} ${HAUTEUR}`} className="courbe-pertes" role="img" aria-label="Courbes des pertes">
      <line x1={MARGE} y1={HAUTEUR - MARGE} x2={LARGEUR - MARGE} y2={HAUTEUR - MARGE} stroke="#64748b" />
      <line x1={MARGE} y1={MARGE} x2={MARGE} y2={HAUTEUR - MARGE} stroke="#64748b" />
      <text x={MARGE} y={MARGE - 10} fill="#94a3b8" fontSize="12">perte</text>
      <text x={LARGEUR - MARGE} y={HAUTEUR - 8} fill="#94a3b8" fontSize="12" textAnchor="end">époque</text>
      <polyline points={ligne('perte_discriminateur')} fill="none" stroke="#f472b6" strokeWidth="2" />
      <polyline points={ligne('perte_generateur')} fill="none" stroke="#38bdf8" strokeWidth="2" />
      <line
        x1={xDe(courante)}
        x2={xDe(courante)}
        y1={MARGE}
        y2={HAUTEUR - MARGE}
        stroke="#facc15"
        strokeDasharray="4 4"
      />
      <text x={MARGE + 8} y={MARGE + 4} fill="#f472b6" fontSize="12">discriminateur</text>
      <text x={MARGE + 8} y={MARGE + 20} fill="#38bdf8" fontSize="12">générateur</text>
    </svg>
  )
}

export default function PageConvergence() {
  const [pertes, setPertes] = useState<Pertes | null>(null)
  const [erreur, setErreur] = useState<string | null>(null)
  const [indice, setIndice] = useState(0)

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}convergence/pertes.json`)
      .then((r) => {
        if (!r.ok) throw new Error('pertes.json introuvable. Lancez « mise run tp21:train ».')
        return r.json() as Promise<Pertes>
      })
      .then((donnees) => {
        setPertes(donnees)
        setIndice(donnees.epoques.length - 1)
      })
      .catch((e: unknown) => setErreur(e instanceof Error ? e.message : String(e)))
  }, [])

  if (erreur) return <section className="page"><p className="erreur">{erreur}</p></section>
  if (!pertes) return <section className="page"><p>Chargement…</p></section>

  const epoque = pertes.epoques[indice]
  const numeroAffiche = String(epoque.numero).padStart(2, '0')

  return (
    <section className="page page-convergence">
      <h2>Observer la convergence</h2>
      <p className="intro">
        Après chaque époque d'entraînement, le générateur a produit les mêmes 64 images à partir de bruits
        fixes. Faites défiler les époques : les chiffres deviennent de plus en plus nets à mesure que le
        générateur et le discriminateur progressent l'un contre l'autre.
      </p>

      <div className="convergence-disposition">
        <div>
          <img
            src={`${import.meta.env.BASE_URL}convergence/epoque-${numeroAffiche}.png`}
            alt={`Images générées à l'époque ${epoque.numero}`}
            className="grille-epoque"
          />
          <label className="curseur curseur-epoque">
            Époque {epoque.numero} / {pertes.epoques[pertes.epoques.length - 1].numero}
            <input
              type="range"
              min={0}
              max={pertes.epoques.length - 1}
              step={1}
              value={indice}
              onChange={(e) => setIndice(Number(e.target.value))}
            />
          </label>
        </div>
        <div>
          <CourbePertes epoques={pertes.epoques} courante={epoque.numero} />
          <p className="legende">
            Le discriminateur (rose) apprend à distinguer vrais et faux chiffres ; le générateur (bleu) apprend
            à le tromper. Pas besoin que ces pertes descendent toujours : un équilibre entre les deux est le
            signe d'un bon entraînement.
          </p>
        </div>
      </div>
    </section>
  )
}
