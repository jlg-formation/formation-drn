import { ACTIONS, NB_ACTIONS } from '../rl/labyrinthe'
import { valeurEtat } from '../rl/entrainement'

type Props = {
  cellule: number
  taille: number
  q: Float64Array
  passages: Uint8Array
}

const COTE = 200
const CENTRE = COTE / 2
// Marges autour de la case : les valeurs y sont écrites, hors de la case.
// La marge verticale est plus petite pour que le SVG tienne dans la hauteur de l'écran.
const MARGE_X = 80
const MARGE_Y = 32
// Flèche collée à son côté : pointe à PROFONDEUR_POINTE dans la case, queue à PROFONDEUR_QUEUE.
const PROFONDEUR_POINTE = 14
const PROFONDEUR_QUEUE = 54
// Position de la valeur de chaque direction, dans l'ordre de ACTIONS : haut, droite, bas, gauche.
// Chaque valeur est juste au-delà du mur de son côté, alignée sur la flèche.
const TEXTES = [
  { x: CENTRE, y: -10, anchor: 'middle' as const },
  { x: COTE + 10, y: CENTRE + 5, anchor: 'start' as const },
  { x: CENTRE, y: COTE + 20, anchor: 'middle' as const },
  { x: -10, y: CENTRE + 5, anchor: 'end' as const },
]
// Côtés de la case dans l'ordre de ACTIONS : haut, droite, bas, gauche.
const COTES = [
  { x1: 0, y1: 0, x2: COTE, y2: 0 },
  { x1: COTE, y1: 0, x2: COTE, y2: COTE },
  { x1: 0, y1: COTE, x2: COTE, y2: COTE },
  { x1: 0, y1: 0, x2: 0, y2: COTE },
]

export function DetailCase({ cellule, taille, q, passages }: Props) {
  const ligne = Math.floor(cellule / taille)
  const colonne = cellule % taille
  const valeurs = Array.from({ length: NB_ACTIONS }, (_, action) => q[cellule * NB_ACTIONS + action])
  const valeurV = valeurEtat(q, passages, cellule)
  const ouvertes = ACTIONS.map((_, indice) => passages[cellule * NB_ACTIONS + indice] === 1)
  // Les flèches ne comparent que les directions ouvertes : un mur n'est pas un choix.
  const valeursOuvertes = valeurs.filter((_, indice) => ouvertes[indice])
  const minOuvertes = Math.min(...valeursOuvertes)
  const maxOuvertes = Math.max(...valeursOuvertes)
  const meilleure = valeurs.reduce(
    (choix, valeur, indice) => (ouvertes[indice] && (choix === -1 || valeur > valeurs[choix]) ? indice : choix),
    -1,
  )

  return (
    <div className="detail-case">
      <h3>
        v({ligne + 1},{colonne + 1}) = {valeurV.toFixed(3)}
      </h3>
      <svg className="detail-svg" viewBox={`-${MARGE_X} -${MARGE_Y} ${COTE + 2 * MARGE_X} ${COTE + 2 * MARGE_Y}`} role="img" aria-label={`Case ${cellule}`}>
        <rect x={0} y={0} width={COTE} height={COTE} fill="#f9fafb" />
        {COTES.map((cote, indice) =>
          ouvertes[indice] ? null : (
            <line key={indice} {...cote} stroke="#111827" strokeWidth={8} strokeLinecap="square" />
          ),
        )}
        {ACTIONS.map((action, indice) => {
          const valeur = valeurs[indice]
          const ouverte = ouvertes[indice]
          // Une direction bloquée reste visible en gris ; l'épaisseur seule porte la comparaison.
          const fraction = !ouverte ? 0 : maxOuvertes > minOuvertes ? (valeur - minOuvertes) / (maxOuvertes - minOuvertes) : 1
          const [ux, uy] = [action.colonne, action.ligne]
          // Ancre au milieu du côté ; la flèche reste à l'intérieur, dirigée vers ce côté.
          const ancre = [CENTRE + ux * CENTRE, CENTRE + uy * CENTRE]
          const queue = [ancre[0] - ux * PROFONDEUR_QUEUE, ancre[1] - uy * PROFONDEUR_QUEUE]
          const pointe = [ancre[0] - ux * PROFONDEUR_POINTE, ancre[1] - uy * PROFONDEUR_POINTE]
          const base = [pointe[0] - ux * 12, pointe[1] - uy * 12]
          const couleur = !ouverte ? '#9ca3af' : indice === meilleure ? '#16a34a' : '#1f2937'
          const tete = [
            pointe,
            [base[0] - uy * 7, base[1] + ux * 7],
            [base[0] + uy * 7, base[1] - ux * 7],
          ]
          // Valeur juste au-delà du mur de son côté.
          const texte = TEXTES[indice]
          return (
            <g key={action.nom}>
              <title>{`Q(${ligne + 1}, ${colonne + 1}, ${action.nom})${ouverte ? '' : ' (mur)'} = ${valeur.toFixed(3)}`}</title>
              <line x1={queue[0]} y1={queue[1]} x2={base[0]} y2={base[1]} stroke={couleur} strokeWidth={3 + 6 * fraction} strokeLinecap="round" />
              <polygon points={tete.map((p) => p.join(',')).join(' ')} fill={couleur} />
              <text
                x={texte.x}
                y={texte.y}
                textAnchor={texte.anchor}
                fontSize={20}
                fontWeight={indice === meilleure ? 700 : 400}
                fill={couleur}
              >
                {valeur.toFixed(3)}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
