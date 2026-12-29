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
  const echelle = Math.max(1e-9, ...valeurs.map((v) => Math.abs(v)))
  const meilleure = meilleureAction(q, cellule)

  return (
    <div className="detail-case">
      <h3>
        Case {cellule} <span className="coords">(ligne {ligne + 1}, colonne {colonne + 1})</span>
      </h3>
      <p className="aide">Valeur Q pour chaque action : plus la barre est longue, plus l'action est jugée bonne.</p>
      <ul className="actions">
        {ACTIONS.map((action, indice) => {
          const valeur = valeurs[indice]
          const ouvert = passages[cellule * NB_ACTIONS + indice] === 1
          const largeur = (Math.abs(valeur) / echelle) * 100
          return (
            <li key={action.nom} className={indice === meilleure ? 'meilleure' : undefined}>
              <span className="nom-action">{action.nom}</span>
              {!ouvert && <span className="mur-tag">mur</span>}
              <span className="barre-piste">
                <span
                  className={valeur >= 0 ? 'barre positive' : 'barre negative'}
                  style={{ width: `${largeur}%` }}
                />
              </span>
              <span className="valeur">{valeur.toFixed(3)}</span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
