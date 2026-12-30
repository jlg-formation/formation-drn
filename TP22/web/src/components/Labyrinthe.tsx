import { NB_ACTIONS } from '../rl/labyrinthe'
import { meilleureAction } from '../rl/valeurs'

const TAILLE_CASE = 100

type Props = {
  taille: number
  passages: Uint8Array
  q: Float64Array
  selection?: number
  dernierChemin: number[]
  cheminGourmand?: number[]
  // Trajet de la politique choisie dans le tableau de comparaison.
  cheminPolitique?: number[]
  // Position de l'agent à dessiner, si elle est affichée.
  agent?: number
  onSelectionner: (cellule: number) => void
}

function centre(cellule: number, taille: number): [number, number] {
  const ligne = Math.floor(cellule / taille)
  const colonne = cellule % taille
  return [colonne * TAILLE_CASE + TAILLE_CASE / 2, ligne * TAILLE_CASE + TAILLE_CASE / 2]
}

function points(chemin: number[], taille: number): string {
  return chemin.map((cellule) => centre(cellule, taille).join(',')).join(' ')
}

// Couleur de la case : vert si la meilleure valeur est positive, rouge si négative.
function couleurCase(valeur: number, echelle: number): string {
  const intensite = Math.min(1, Math.abs(valeur) / echelle)
  return valeur >= 0 ? `rgba(34, 197, 94, ${intensite * 0.8})` : `rgba(239, 68, 68, ${intensite * 0.8})`
}

export function Labyrinthe({
  taille,
  passages,
  q,
  selection,
  dernierChemin,
  cheminGourmand,
  cheminPolitique,
  agent,
  onSelectionner,
}: Props) {
  const n = taille * taille
  const meilleures = Array.from({ length: n }, (_, cellule) => meilleureAction(q, cellule))
  const valeursMax = Array.from({ length: n }, (_, cellule) => q[cellule * NB_ACTIONS + meilleures[cellule]])
  const echelle = Math.max(1e-9, ...valeursMax.map((v) => Math.abs(v)))
  const taille_svg = taille * TAILLE_CASE

  const murs: string[] = []
  for (let cellule = 0; cellule < n; cellule++) {
    const ligne = Math.floor(cellule / taille)
    const colonne = cellule % taille
    const x = colonne * TAILLE_CASE
    const y = ligne * TAILLE_CASE
    const T = TAILLE_CASE
    // Un côté fermé est tracé une seule fois : haut et gauche pour toutes les cases, droite et bas pour le bord.
    if (passages[cellule * NB_ACTIONS + 0] === 0) murs.push(`M${x},${y}h${T}`)
    if (passages[cellule * NB_ACTIONS + 3] === 0) murs.push(`M${x},${y}v${T}`)
    if (colonne === taille - 1 && passages[cellule * NB_ACTIONS + 1] === 0) murs.push(`M${x + T},${y}v${T}`)
    if (ligne === taille - 1 && passages[cellule * NB_ACTIONS + 2] === 0) murs.push(`M${x},${y + T}h${T}`)
  }

  return (
    <svg
      className="labyrinthe"
      viewBox={`0 0 ${taille_svg} ${taille_svg}`}
      role="img"
      aria-label={`Labyrinthe ${taille} par ${taille}`}
    >
      <defs>
        <marker id="fleche" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0,0 L10,5 L0,10 z" fill="#1f2937" />
        </marker>
      </defs>

      {Array.from({ length: n }, (_, cellule) => {
        const [cx, cy] = centre(cellule, taille)
        const x = cx - TAILLE_CASE / 2
        const y = cy - TAILLE_CASE / 2
        const valeur = valeursMax[cellule]
        const fleche = valeur !== 0
        const action = meilleures[cellule]
        const dx = [0, 1, 0, -1][action] * 32
        const dy = [-1, 0, 1, 0][action] * 32
        return (
          <g key={cellule} onClick={() => onSelectionner(cellule)} className="case">
            <rect x={x} y={y} width={TAILLE_CASE} height={TAILLE_CASE} fill={couleurCase(valeur, echelle)} />
            {fleche && (
              <line
                x1={cx}
                y1={cy}
                x2={cx + dx}
                y2={cy + dy}
                stroke="#1f2937"
                strokeWidth={5}
                markerEnd="url(#fleche)"
              />
            )}
            {selection === cellule && (
              <rect
                x={x + 4}
                y={y + 4}
                width={TAILLE_CASE - 8}
                height={TAILLE_CASE - 8}
                fill="none"
                stroke="#eab308"
                strokeWidth={8}
              />
            )}
          </g>
        )
      })}

      <path d={murs.join(' ')} stroke="#111827" strokeWidth={8} strokeLinecap="round" fill="none" />

      {dernierChemin.length > 1 && (
        <polyline points={points(dernierChemin, taille)} fill="none" stroke="#2563eb" strokeWidth={4} strokeDasharray="10 8" />
      )}
      {cheminGourmand && cheminGourmand.length > 1 && (
        <polyline points={points(cheminGourmand, taille)} fill="none" stroke="#f97316" strokeWidth={7} strokeLinejoin="round" opacity={0.85} />
      )}
      {cheminPolitique && cheminPolitique.length > 1 && (
        <polyline points={points(cheminPolitique, taille)} fill="none" stroke="#7c3aed" strokeWidth={6} strokeLinejoin="round" opacity={0.9} />
      )}

      {agent !== undefined && (
        <circle cx={centre(agent, taille)[0]} cy={centre(agent, taille)[1]} r={26} fill="#2563eb" stroke="#ffffff" strokeWidth={6} pointerEvents="none" />
      )}

      <text x={TAILLE_CASE / 2} y={TAILLE_CASE / 2 + 12} textAnchor="middle" fontSize={44} fontWeight={700} fill="#111827" pointerEvents="none">
        S
      </text>
      <text
        x={taille_svg - TAILLE_CASE / 2}
        y={taille_svg - TAILLE_CASE / 2 + 12}
        textAnchor="middle"
        fontSize={44}
        fontWeight={700}
        fill="#111827"
        pointerEvents="none"
      >
        E
      </text>
    </svg>
  )
}
