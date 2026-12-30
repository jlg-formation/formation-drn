import type { Statistique } from '../rl/entrainement'
import { POLITIQUES, type Politique, type ResultatPolitique } from '../rl/politiques'

const LARGEUR = 640
const HAUTEUR = 240
const MARGE = { gauche: 52, droite: 16, haut: 16, bas: 28 }
const POINTS_MAX = 400
const FENETRE_MOYENNE = 50

// Moyenne mobile sur les `fenetre` dernières valeurs, calculée en sommes préfixes.
function moyenneMobile(valeurs: number[], fenetre: number): number[] {
  const somme = new Float64Array(valeurs.length + 1)
  for (let i = 0; i < valeurs.length; i++) somme[i + 1] = somme[i] + valeurs[i]
  return valeurs.map((_, i) => {
    const debut = Math.max(0, i + 1 - fenetre)
    return (somme[i + 1] - somme[debut]) / (i + 1 - debut)
  })
}

// Garde au plus POINTS_MAX points tout en gardant le premier et le dernier.
function indicesAffichage(longueur: number): number[] {
  const pas = Math.max(1, Math.ceil(longueur / POINTS_MAX))
  const indices: number[] = []
  for (let i = 0; i < longueur; i += pas) indices.push(i)
  if (indices[indices.length - 1] !== longueur - 1) indices.push(longueur - 1)
  return indices
}

type ProprietesGraphique = {
  titre: string
  valeurs: number[]
  episodes: number[]
  unite: string
}

function Graphique({ titre, valeurs, episodes, unite }: ProprietesGraphique) {
  if (valeurs.length === 0) {
    return (
      <figure>
        <figcaption>{titre}</figcaption>
        <p className="aide">Pas encore d'épisode.</p>
      </figure>
    )
  }
  const moyenne = moyenneMobile(valeurs, FENETRE_MOYENNE)
  const indices = indicesAffichage(valeurs.length)
  const min = Math.min(...valeurs)
  const max = Math.max(...valeurs, min + 1)
  const largeurTrace = LARGEUR - MARGE.gauche - MARGE.droite
  const hauteurTrace = HAUTEUR - MARGE.haut - MARGE.bas
  const x = (i: number) => MARGE.gauche + (valeurs.length <= 1 ? 0 : (i / (valeurs.length - 1)) * largeurTrace)
  const y = (v: number) => MARGE.haut + (1 - (v - min) / (max - min)) * hauteurTrace
  const polyligne = (serie: number[]) => indices.map((i) => `${x(i).toFixed(1)},${y(serie[i]).toFixed(1)}`).join(' ')
  const graduations = [min, (min + max) / 2, max]

  return (
    <figure>
      <figcaption>{titre}</figcaption>
      <svg viewBox={`0 0 ${LARGEUR} ${HAUTEUR}`} role="img" aria-label={titre}>
        {graduations.map((g) => (
          <g key={g}>
            <line x1={MARGE.gauche} x2={LARGEUR - MARGE.droite} y1={y(g)} y2={y(g)} className="grille" />
            <text x={MARGE.gauche - 6} y={y(g) + 4} textAnchor="end" className="axe">
              {Math.round(g * 10) / 10}
            </text>
          </g>
        ))}
        <text x={MARGE.gauche} y={HAUTEUR - 6} className="axe">
          épisode {episodes[0]}
        </text>
        <text x={LARGEUR - MARGE.droite} y={HAUTEUR - 6} textAnchor="end" className="axe">
          épisode {episodes[episodes.length - 1]} ({unite})
        </text>
        <polyline points={polyligne(valeurs)} className="courbe-brute" />
        <polyline points={polyligne(moyenne)} className="courbe-moyenne" />
      </svg>
    </figure>
  )
}

type Props = {
  historique: Statistique[]
  premiers: Statistique[]
  episodes: number
  epsilon: number
  maxPas: number
  comparaison?: ResultatPolitique[]
  onComparer: () => void
  politiqueTracee?: Politique
  onTracer: (politique: Politique | undefined) => void
}

export function Statistiques({
  historique,
  premiers,
  episodes,
  epsilon,
  maxPas,
  comparaison,
  onComparer,
  politiqueTracee,
  onTracer,
}: Props) {
  const derniers = historique.slice(-100)
  const reussite = derniers.length === 0 ? 0 : derniers.filter((s) => s.succes).length / derniers.length
  const derniers50 = historique.slice(-FENETRE_MOYENNE)
  const pasMoyen = derniers50.length === 0 ? 0 : derniers50.reduce((total, s) => total + s.pas, 0) / derniers50.length
  const episodesAff = historique.map((s) => s.episode)
  const dernieres = historique.slice(-5)

  return (
    <section className="carte statistiques">
      <h2>Statistiques</h2>
      <div className="kpis">
        <div>
          <span className="kpi-valeur">{episodes}</span>
          <span className="kpi-label">épisodes</span>
        </div>
        <div>
          <span className="kpi-valeur">{epsilon.toFixed(3)}</span>
          <span className="kpi-label">ε actuel</span>
        </div>
        <div>
          <span className="kpi-valeur">{Math.round(reussite * 100)} %</span>
          <span className="kpi-label">succès (100 derniers)</span>
        </div>
        <div>
          <span className="kpi-valeur">{pasMoyen.toFixed(1)}</span>
          <span className="kpi-label">pas moyens (50 derniers, max {maxPas})</span>
        </div>
      </div>

      <div className="comparaison-entete">
        <button type="button" onClick={onComparer}>
          Comparer les politiques
        </button>
      </div>

      <table className="comparaison">
        <caption>Politiques sur ce labyrinthe</caption>
        <thead>
          <tr>
            <th>Politique</th>
            <th>Pas</th>
            <th>Retour</th>
            <th>Issue</th>
          </tr>
        </thead>
        <tbody>
          {POLITIQUES.map((p) => {
            const r = comparaison?.find((resultat) => resultat.politique === p.id)
            const selectionnee = politiqueTracee === p.id
            const issue = r === undefined ? '' : r.succes ? '✔ sortie' : r.boucle ? '↻ boucle' : '✘ non sortie'
            return (
              <tr key={p.id} className={selectionnee ? 'choisie' : undefined}>
                <td>
                  {r === undefined ? (
                    p.nom
                  ) : (
                    <button
                      type="button"
                      className="bouton-politique"
                      aria-pressed={selectionnee}
                      onClick={() => onTracer(selectionnee ? undefined : p.id)}
                    >
                      {p.nom}
                    </button>
                  )}
                </td>
                <td>{r?.pas ?? ''}</td>
                <td>{r ? r.retour.toFixed(2) : ''}</td>
                <td>{issue}</td>
              </tr>
            )
          })}
        </tbody>
      </table>

      <Graphique
        titre="Nombre de pas par épisode (gris : brut, noir : moyenne mobile sur 50)"
        valeurs={historique.map((s) => s.pas)}
        episodes={episodesAff}
        unite="pas"
      />
      <Graphique
        titre="Retour cumulé par épisode"
        valeurs={historique.map((s) => s.retour)}
        episodes={episodesAff}
        unite="retour"
      />

      <div className="listes">
        <div>
          <h3>Premiers épisodes</h3>
          <ol start={premiers.length ? premiers[0].episode : 1}>
            {premiers.map((s) => (
              <li key={s.episode}>
                {s.pas} pas {s.succes ? '✔ sortie' : '✘ non sorti'}
              </li>
            ))}
          </ol>
        </div>
        <div>
          <h3>Derniers épisodes</h3>
          <ol start={dernieres.length ? dernieres[0].episode : 1}>
            {dernieres.map((s) => (
              <li key={s.episode}>
                {s.pas} pas {s.succes ? '✔ sortie' : '✘ non sorti'}
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  )
}
