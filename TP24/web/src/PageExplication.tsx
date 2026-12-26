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
        <li><strong>État</strong> : position de la raquette, position et vitesse de la balle, briques encore présentes. Le réseau en déduit quatre repères pour se placer : les écarts raquette–balle et raquette–point de chute prévu (rebonds sur les murs compris), le temps restant avant que la balle arrive à la raquette, et l'urgence (la distance à parcourir rapportée à ce que la raquette peut encore couvrir).</li>
        <li><strong>Actions</strong> : aller à gauche, rester immobile, aller à droite. L'agent décide tous les 4 pas de jeu et garde la même action entre deux décisions.</li>
        <li><strong>Récompense</strong> : +1 par brique, −1 si la balle tombe, +5 si toutes les briques sont détruites.</li>
        <li><strong>Q-learning profond</strong> : un réseau dense (2 × 128 neurones) estime la valeur de chaque action ; il est entraîné sur une cible de Bellman qui additionne les récompenses de 3 décisions puis la valeur estimée de l'état atteint (Double DQN), avec mémoire de rejeu et un réseau cible qui suit lentement le réseau entraîné.</li>
        <li><strong>Exploration</strong> : ε décroît de 1 (aléatoire) à 0,05 au fil des pas.</li>
        <li><strong>Sélection</strong> : le modèle est évalué régulièrement sans hasard, et seul le meilleur est exporté pour ce site.</li>
      </ul>
    </main>
  )
}

export default PageExplication
