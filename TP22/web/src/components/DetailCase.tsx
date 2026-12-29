import { ACTIONS, NB_ACTIONS } from '../rl/labyrinthe'
import { meilleureAction } from '../rl/entrainement'

type Props = {
  cellule: number
  taille: number
  q: Float64Array
  passages: Uint8Array
}

export function DetailCase({ cellule, taille, q, passages }: Props) {
  const ligne = Math.floor(cellule / taille)
  const colonne = cellule % taille
  const valeurs = Array.from({ length: NB_ACTIONS }, (_, action) => q[cellule * NB_ACTIONS + action])
  const ouvertes = ACTIONS.map((_, indice) => passages[cellule * NB_ACTIONS + indice] === 1)
  // Les barres ne comparent que les directions ouvertes : un mur n'est pas un choix.
  const valeursOuvertes = valeurs.filter((_, indice) => ouvertes[indice])
  const minOuvertes = Math.min(...valeursOuvertes)
  const maxOuvertes = Math.max(...valeursOuvertes)
  const meilleure = meilleureAction(q, cellule)

  return (
    <div className="detail-case">
      <h3>
        Case {cellule} <span className="coords">(ligne {ligne + 1}, colonne {colonne + 1})</span>
      </h3>
      <p className="aide">Barre : plus elle est longue, meilleure est l'action.</p>
      <ul className="actions">
        {ACTIONS.map((action, indice) => {
          const valeur = valeurs[indice]
          const ouvert = ouvertes[indice]
          const fraction = maxOuvertes > minOuvertes ? (valeur - minOuvertes) / (maxOuvertes - minOuvertes) : 1
          return (
            <li key={action.nom} className={indice === meilleure ? 'meilleure' : undefined}>
              <span className="nom-action">{action.nom}</span>
              <span className={ouvert ? undefined : 'mur-tag'}>{ouvert ? '' : 'mur'}</span>
              <span className="barre-piste">
                {ouvert && <span className="barre" style={{ width: `${fraction * 100}%` }} />}
              </span>
              <span className={ouvert ? 'valeur' : 'valeur mur-valeur'}>{valeur.toFixed(3)}</span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
