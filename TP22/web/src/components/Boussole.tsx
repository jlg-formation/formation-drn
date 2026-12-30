// Graduations : une tous les 15°, plus longue tous les 45°.
const GRADUATIONS = Array.from({ length: 24 }, (_, i) => {
  const angle = (i * Math.PI) / 12
  const rayon = i % 3 === 0 ? 30 : 34
  const sin = Math.sin(angle)
  const cos = Math.cos(angle)
  return { x1: 60 + 38 * sin, y1: 60 - 38 * cos, x2: 60 + rayon * sin, y2: 60 - rayon * cos }
})

export function Boussole() {
  return (
    <svg className="boussole" viewBox="0 0 120 120" role="img" aria-label="Boussole : le nord est en haut du labyrinthe">
      <title>Boussole : le nord est en haut du labyrinthe</title>
      <circle cx="60" cy="60" r="56" className="boussole-fond" />
      <circle cx="60" cy="60" r="38" className="boussole-anneau" />
      {GRADUATIONS.map((g, i) => (
        <line key={i} x1={g.x1} y1={g.y1} x2={g.x2} y2={g.y2} className="boussole-graduation" />
      ))}
      <polygon points="60,18 54,60 66,60" className="boussole-nord" />
      <polygon points="60,102 54,60 66,60" className="boussole-sud" />
      <circle cx="60" cy="60" r="3" className="boussole-centre" />
      <text x="60" y="15" className="boussole-lettre boussole-lettre-nord">N</text>
      <text x="105" y="60" className="boussole-lettre">E</text>
      <text x="60" y="105" className="boussole-lettre">S</text>
      <text x="15" y="60" className="boussole-lettre">O</text>
    </svg>
  )
}
