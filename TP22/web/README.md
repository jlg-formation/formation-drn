# TP22 — Q-learning dans un labyrinthe

Premier TP de reinforcement learning : un agent apprend à sortir d'un labyrinthe
généré aléatoirement, par **Q-learning tabulaire** avec une politique **ε-greedy**.
C'est le « hello world » du RL.

L'application est un site Vite + React + TypeScript. L'entraînement tourne dans un
**Web Worker**, donc il continue même si la fenêtre n'est pas active.

## Lancer le projet

```bash
mise run tp22:web
# ou
bun --cwd TP22/web run dev
```

## Ce qui est fourni

- **Labyrinthe** généré aléatoirement (backtracker itératif), taille configurable de 4 à 15.
- **Entrée** en haut à gauche, **sortie** en bas à droite.
- **Aide** (icône « ? » dans l'en-tête) : boîte de dialogue qui explique le projet, les équations de Bellman
  simplifiées pour ce labyrinthe, la mise à jour Q-learning, ε-greedy, les scénarios et les limites.
  Elle affiche les valeurs α, γ, ε, seed et limite de pas actuelles.
- **Vue des valeurs Q** : chaque case est colorée selon sa valeur V(s), soit le maximum des Q(s, a)
  sur les quatre directions, murs compris. Une flèche indique l'action gloutonne. Un clic sur une case dessine
  la case avec ses murs, une flèche par direction accompagnée de sa valeur Q, et un titre
  `v(ligne, colonne) = V(s)` (numérotation à partir de 1). L'épaisseur de la flèche est d'autant
  plus grande que la valeur est bonne, et la meilleure est en vert. Les directions bloquées par un mur
  sont dessinées en gris, avec leur valeur, et comparées aux autres.
  La cible d'apprentissage utilise aussi ce maximum sur les quatre directions. Au survol d'une valeur,
  une info-bulle indique la paire, par exemple `Q(5, 6, est) = 0.842`.
- **Politique de l'agent** (premier champ des paramètres) : Bellman (apprise) entraîne la table Q avec ε-greedy ;
  Aléatoire, Main gauche et Priorité absolue sont des politiques fixes jouées par l'agent, sans mise à jour de Q.
  Appliquer remet l'apprentissage à zéro.
- **Statistiques** en SVG fait maison, sans bibliothèque de graphiques :
  - nombre de pas par épisode, avec moyenne mobile sur 50 épisodes ;
  - retour (somme des récompenses) par épisode ;
  - indicateurs : épisodes, taux de succès, pas moyens, ε courant ;
  - liste des 5 premiers et des 5 derniers épisodes ;
  - tableau de comparaison de quatre politiques (aléatoire, main gauche, priorité absolue, Bellman apprise), calculé
    à la demande par le bouton « Comparer les politiques » : pas, retour et issue. Cliquer sur une ligne trace son
    trajet en violet sur le labyrinthe.
- **Persistance** : l'état (table Q, historique, générateur, configuration) est sauvegardé
  dans IndexedDB toutes les 5 secondes, entre deux épisodes. Au rechargement, l'apprentissage reprend là où il s'était arrêté.
- **Rythme de l'agent** (section « Rythme de l'agent ») :
  - **Vitesse choisie** (1 à 30 pas/s, défaut 10) : mode pas à pas. Le worker joue un pas à la fois, à la cadence choisie,
    et la page affiche l'agent en temps réel. Chaque pas est un vrai pas d'apprentissage, donc l'entraînement est plus lent.
  - **Maximum (sans cadence ni animation)** : mode rapide. L'entraînement tourne à pleine vitesse en arrière-plan,
    sans animation de l'agent.

## Algorithme

Mise à jour du Q-learning à chaque pas :

```
Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

- Sur la sortie (état terminal), le terme `γ · max Q(s')` est nul. Le max porte sur les quatre directions de `s'`, murs compris.
- Une tentative de passage dans un mur laisse l'agent sur place, applique la pénalité
  `mur` et compte comme un pas.
- Politique ε-greedy : avec probabilité ε, action aléatoire ; sinon, action gloutonne
  (les ex æquo sont départagés au hasard avec le générateur de l'agent).
- ε décroît linéairement de `ε début` à `ε fin` sur un nombre donné d'épisodes.

## Paramètres

| Paramètre            | Défaut | Rôle                                                  |
|----------------------|--------|-------------------------------------------------------|
| Taille               | 10     | Côté du labyrinthe, de 4 à 15 (au-delà, l'apprentissage devient lent) |
| Graine (seed)        | 42     | Génère le labyrinthe et la suite aléatoire de l'agent |
| α (taux d'apprentissage) | 0.1 | Vitesse de mise à jour de Q                        |
| γ (facteur d'escompte)   | 0.9 | Poids des récompenses futures, entre 0 et 1         |
| ε début / ε fin      | 1.0 / 0.05 | Exploration initiale et finale                    |
| Épisodes de décroissance de ε | 500 | Nombre d'épisodes pour passer de ε début à ε fin |
| Pas maximum par épisode | 500 | Limite de pas ; l'épisode se termine à cette limite sans succès |

## Scénarios de récompenses

Les récompenses sont données par `sortie` (atteindre la sortie), `mur` (heurter un mur)
et `pas` (chaque pas réussi, la « fatigue »). Les scénarios 1 à 4 sont verrouillés : leurs
trois valeurs sont affichées mais non modifiables. Seul le scénario 5 « Personnalisé »
permet de régler les trois valeurs. Ses valeurs sont mémorisées (et persistées) : elles
sont retrouvées si l'on repasse sur le scénario 5 après un autre choix. La première
fois, elles reprennent les valeurs du scénario 2.

Comme les autres paramètres, le changement de scénario ne prend effet qu'après
« Appliquer et réinitialiser ».

| # | Scénario           | Sortie | Mur | Pas   | Remarque                              |
|---|--------------------|--------|-----|-------|---------------------------------------|
| 1 | Fatigue seule      | 1      | 0   | −0.01 | Aucune pénalité de mur                |
| 2 | Équilibré          | 10     | −1  | −0.1  | Scénario par défaut                   |
| 3 | Murs douloureux    | 10     | −5  | −0.05 | Les murs pèsent lourd                 |
| 4 | Sans fatigue       | 10     | −1  | 0     | Sans pénalité de pas : la limite de pas évite les boucles infinies |
| 5 | Personnalisé       | libre  | libre | libre | Valeurs réglables par l'utilisateur |

## Reproductibilité

Le labyrinthe et l'agent utilisent chacun un générateur pseudo-aléatoire (mulberry32)
initialisé avec la graine. Avec la même configuration, la table Q obtenue est identique.
Un apprentissage interrompu puis repris donne le même résultat qu'un apprentissage continu.

## Limites de l'apprentissage en arrière-plan

- Le Web Worker n'est pas ralenti comme les minuteurs d'un onglet inactif. L'entraînement
  continue donc tant que le navigateur est ouvert, même si la fenêtre n'est pas active.
- Si le navigateur ou l'onglet est fermé, l'apprentissage s'arrête. Il reprend à
  l'ouverture suivante, à partir de la sauvegarde IndexedDB.
- Un Service Worker n'a pas été retenu : il est conçu pour le cache et les requêtes réseau,
  pas pour des calculs longs qui doivent survivre à la fermeture de la page.

## Structure

```
TP22/web/
├── src/
│   ├── rl/
│   │   ├── rng.ts            générateur pseudo-aléatoire (mulberry32)
│   │   ├── labyrinthe.ts     génération et déplacements
│   │   ├── configuration.ts  paramètres, scénarios, bornes
│   │   ├── entrainement.ts   Q-learning, ε-greedy, politique gloutonne
│   │   ├── messages.ts       messages entre page et worker
│   │   └── persistance.ts    sauvegarde IndexedDB
│   ├── entrainement.worker.ts  boucle d'apprentissage en arrière-plan
│   ├── components/
│   │   ├── Labyrinthe.tsx    vue SVG du labyrinthe et des valeurs Q
│   │   ├── DetailCase.tsx    valeurs Q d'une case
│   │   ├── Parametres.tsx    formulaire de configuration
│   │   ├── Statistiques.tsx  graphiques SVG et tableaux
│   │   └── …
│   └── App.tsx
└── package.json
```
