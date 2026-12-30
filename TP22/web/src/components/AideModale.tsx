import { useEffect, useRef, useState } from 'react'
import { SCENARIOS, type Configuration } from '../rl/configuration'

type Props = { configuration: Configuration }

const nombre = (valeur: number) => valeur.toLocaleString('fr-FR', { maximumFractionDigits: 4 })

export function AideModale({ configuration: c }: Props) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const [ouverte, setOuverte] = useState(false)

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return
    if (ouverte && !dialog.open) dialog.showModal()
    if (!ouverte && dialog.open) dialog.close()
  }, [ouverte])

  return (
    <>
      <button
        type="button"
        className="bouton-aide"
        onClick={() => setOuverte(true)}
        aria-label="Aide : explications et équations de Bellman"
        title="Aide"
      >
        <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
          <circle cx="12" cy="12" r="10" fill="none" stroke="currentColor" strokeWidth="2" />
          <path
            d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 2.5-3 4.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
          />
          <circle cx="12" cy="17.5" r="1.3" fill="currentColor" />
        </svg>
      </button>

      {/* Le dialogue n'a pas de marge : un clic sur lui-même tombe sur le fond, à l'extérieur du contenu. */}
      <dialog
        ref={dialogRef}
        className="aide-modale"
        onClose={() => setOuverte(false)}
        onClick={(e) => {
          if (e.target === dialogRef.current) setOuverte(false)
        }}
      >
        <div className="aide-entete">
          <h2>Aide : agent Q-learning dans un labyrinthe</h2>
          <button type="button" className="bouton-fermer" onClick={() => setOuverte(false)} aria-label="Fermer">
            ×
          </button>
        </div>

        <div className="aide-contenu">
          <section>
            <h3>1. Le problème</h3>
            <p>
              Un agent part de la case d'entrée, en haut à gauche (L1, C1), et doit atteindre la sortie, en bas à droite
              (L{c.taille}, C{c.taille}). Le labyrinthe de {c.taille} × {c.taille} cases est généré à partir de la graine{' '}
              <code>{c.seed}</code>. L'agent ne connaît pas le labyrinthe : il apprend uniquement en essayant.
            </p>
            <p>
              À chaque pas, il choisit une direction parmi <strong>nord, est, sud, ouest</strong> (le nord est en haut du labyrinthe). Si le côté est
              ouvert, il se déplace. Si c'est un mur, il reste sur place.
            </p>
          </section>

          <section>
            <h3>2. Les récompenses</h3>
            <p>Chaque action donne une récompense r, selon ce qui se passe :</p>
            <ul>
              <li>
                <strong>pas ouvert</strong> : r = <code>pas</code> ({nombre(c.recompenses.pas)}). C'est la fatigue.
              </li>
              <li>
                <strong>mur</strong> : r = <code>mur</code> ({nombre(c.recompenses.mur)}). L'agent ne bouge pas.
              </li>
              <li>
                <strong>arrivée à la sortie</strong> : r = <code>pas</code> + <code>sortie</code> (
                {nombre(c.recompenses.sortie)}).
              </li>
            </ul>
          </section>

          <section>
            <h3>3. Les équations de Bellman</h3>
            <p>
              La <em>valeur d'une action</em> Q(s, a) est la récompense immédiate plus la meilleure valeur atteignable
              depuis le nouvel état s', pondérée par le facteur d'escompte γ :
            </p>
            <pre>Q*(s, a) = r + γ · max<sub>a'</sub> Q*(s', a')</pre>
            <p>
              Dans ce projet, l'environnement est déterministe : une action mène toujours au même s'. Il n'y a donc pas
              de moyenne sur plusieurs issues, et l'équation ne contient qu'un seul terme de transition.
            </p>
            <p>
              La <em>valeur d'une case</em> V(s) est la meilleure Q(s, a) parmi les quatre directions, murs compris.
              Un mur est une action comme les autres : elle laisse l'agent sur place et coûte la pénalité{' '}
              <code>mur</code>, donc sa Q est généralement plus basse :
            </p>
            <pre>V(s) = max<sub>a</sub> Q(s, a)</pre>
            <p>
              Sur la sortie, il n'y a plus rien à espérer : la valeur future est nulle. Le terme γ · V(s') disparaît donc
              après l'arrivée.
            </p>
          </section>

          <section>
            <h3>4. La mise à jour Q-learning</h3>
            <p>Après chaque action, la valeur est corrigée vers la cible observée :</p>
            <pre>Q(s, a) ← Q(s, a) + α · [ r + γ · V(s') − Q(s, a) ]</pre>
            <ul>
              <li>
                <strong>α</strong> (taux d'apprentissage) : part de l'erreur prise en compte à chaque pas. Valeur actuelle :{' '}
                <code>{nombre(c.alpha)}</code>.
              </li>
              <li>
                <strong>γ</strong> (escompte) : poids accordé au futur. Plus γ est proche de 1, plus l'agent anticipe
                la sortie lointaine. Valeur actuelle : <code>{nombre(c.gamma)}</code>.
              </li>
              <li>
                <strong>V(s')</strong> : meilleure valeur des quatre directions de la case d'arrivée. Elle est mise à jour pendant
                l'apprentissage, donc les valeurs se propagent de la sortie vers l'entrée.
              </li>
            </ul>
          </section>

          <section>
            <h3>5. Choisir une action : ε-greedy</h3>
            <p>
              Avec la probabilité ε, l'agent tire une direction au hasard (exploration). Sinon, il prend la direction de
              plus grande Q (exploitation). Les ex æquo sont départagés au hasard.
            </p>
            <p>
              ε diminue linéairement de <code>{nombre(c.epsilonDebut)}</code> à <code>{nombre(c.epsilonFin)}</code>{' '}
              sur les <code>{c.epsilonEpisodes}</code> premiers épisodes, puis reste à sa valeur finale. Le tirage
              aléatoire utilise la graine <code>{c.seed}</code> : deux entraînements identiques donnent le même résultat.
            </p>
          </section>

          <section>
            <h3>6. Un épisode</h3>
            <p>
              Un épisode commence à l'entrée et s'arrête à la sortie, ou après <code>{c.maxPas}</code> pas, pour éviter
              qu'un agent erre indéfiniment. Les statistiques retiennent le nombre de pas, le retour cumulé (somme des
              récompenses), le succès et la valeur de ε.
            </p>
          </section>

          <section>
            <h3>7. Lire l'interface</h3>
            <ul>
              <li>
                <strong>v(L, C) = V</strong> : valeur de la case, au clic sur une case du labyrinthe.
              </li>
              <li>
                <strong>Flèches</strong> : valeurs Q(s, a) de la case, une par direction. Les murs sont grisés mais
                comparés aux autres, la meilleure direction est en vert, et l'épaisseur croît avec la valeur. Survoler une valeur
                affiche <code>Q(L, C, direction)</code>.
              </li>
              <li>
                <strong>Chemin gourmand (orange)</strong> : suite de cases suivie en prenant toujours la meilleure
                direction depuis l'entrée.
              </li>
              <li>
                <strong>Statistiques</strong> : pas par épisode, retour, succès et ε. La courbe brute est en gris, la
                moyenne glissante est en noir.
              </li>
              <li>
                <strong>Appliquer et réinitialiser</strong> : remet l'apprentissage à zéro avec les paramètres saisis.
              </li>
            </ul>
          </section>

          <section>
            <h3>8. Comparer des politiques</h3>
            <p>
              Le champ « Politique de l'agent » des paramètres choisit ce que joue l'agent. Avec Bellman (apprise), il
              apprend la table Q. Avec une politique fixe, il joue cette règle sans jamais modifier Q : les épisodes et
              les statistiques montrent son comportement. Appliquer remet l'apprentissage à zéro.
            </p>
            <p>
              Le bouton « Comparer les politiques » des statistiques rejoue le labyrinthe actuel avec les quatre politiques
              fixes, sans apprentissage, et fige le résultat au moment du clic. Le tableau reste vide tant qu'on n'a pas
              cliqué, et se vide à nouveau après « Appliquer et réinitialiser ». Chaque ligne indique le nombre de
              pas, le retour cumulé et si la sortie est atteinte. Cliquer sur une ligne trace son trajet en violet.
            </p>
            <ul>
              <li>
                <strong>Aléatoire</strong> : tire une direction ouverte au hasard, avec la graine configurée.
              </li>
              <li>
                <strong>Main gauche</strong> : suit la règle « gauche, tout droit, droite, demi-tour » par rapport à
                l'orientation du dernier déplacement. Politique fixe : l'agent la joue sans modifier Q.
              </li>
              <li>
                <strong>Priorité absolue</strong> : essaie toujours ouest, puis nord, est, sud. Elle peut tourner en
                rond, ce qui est signalé par « boucle ».
              </li>
              <li>
                <strong>Bellman (apprise)</strong> : à chaque case, la meilleure des quatre Q(s, a), murs compris. Elle n'apprend pas elle-même : elle joue les Q déjà apprises.
              </li>
            </ul>
          </section>

          <section>
            <h3>9. Les scénarios</h3>
            <p>
              Le scénario règle les trois récompenses. Les valeurs réglées dans l'application sont toujours celles de
              la configuration active.
            </p>
            <table>
              <thead>
                <tr>
                  <th>Scénario</th>
                  <th>sortie</th>
                  <th>mur</th>
                  <th>pas</th>
                </tr>
              </thead>
              <tbody>
                {SCENARIOS.map((s) => (
                  <tr key={s.id}>
                    <td>{s.nom}</td>
                    <td>{nombre(s.recompenses.sortie)}</td>
                    <td>{nombre(s.recompenses.mur)}</td>
                    <td>{nombre(s.recompenses.pas)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p>
              Le scénario <em>Personnalisé</em> permet de régler les trois valeurs librement. Les pièges n'existent pas
              dans ce projet.
            </p>
          </section>

          <section>
            <h3>10. Limites et choix</h3>
            <ul>
              <li>
                <strong>Q-learning tabulaire</strong> : une valeur par couple (case, direction). Pas de SARSA, ni de
                réseau de neurones : c'est l'exemple de base du RL.
              </li>
              <li>
                <strong>Politique gloutonne</strong> : le choix d'action pendant l'entraînement et le chemin gourmand
                regardent les quatre directions, murs compris. L'apprentissage utilise la même règle pour sa cible.
              </li>
              <li>
                <strong>Entraînement en arrière-plan</strong> : il tourne dans un Web Worker, donc il continue quand
                l'onglet n'est pas actif. Le navigateur peut toutefois ralentir un onglet masqué.
              </li>
              <li>
                <strong>Historique</strong> : seuls les 20 000 derniers épisodes sont gardés pour la courbe.
              </li>
            </ul>
          </section>
        </div>
      </dialog>
    </>
  )
}
