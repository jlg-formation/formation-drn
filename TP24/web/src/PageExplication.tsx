type Props = {
  onRetour: () => void
}

function PageExplication({ onRetour }: Props) {
  return (
    <main className="page page-explication">
      <header>
        <a className="lien" href="#jeu" onClick={(e) => { e.preventDefault(); onRetour() }}>← Retour au jeu</a>
        <h1>Comment l'agent apprend</h1>
        <p className="aide">
          Un agent apprend à jouer au casse-briques par essai-erreur, sans règle écrite à l'avance.
        </p>
      </header>
      <ul className="explication-liste">
        <li><strong>État</strong> : position de la raquette, position et vitesse de la balle, briques encore présentes.</li>
        <li><strong>Actions</strong> : aller à gauche, rester immobile, aller à droite.</li>
        <li><strong>Récompense</strong> : +1 par brique, −1 si la balle tombe, +5 si toutes les briques sont détruites.</li>
        <li><strong>Q-learning profond</strong> : un réseau dense (2 × 128 neurones) estime la valeur de chaque action ; il est entraîné sur la cible de Bellman r + γ·max Q(s′), avec mémoire de rejeu et réseau cible figé.</li>
        <li><strong>Exploration</strong> : ε décroît de 1 (aléatoire) à 0,05 au fil des pas.</li>
      </ul>
    </main>
  )
}

export default PageExplication
