# TP23 : DQN sur CartPole, avec et sans réseau cible

Site web interactif qui entraîne un agent DQN (Deep Q-Network) à équilibrer un balai sur un chariot (CartPole), avec **TensorFlow.js** directement dans le navigateur.

Deux panneaux côte à côte :

- **DQN simple** : un seul réseau. La cible de l'erreur est calculée avec le réseau qu'on est en train de modifier, ce qui rend l'apprentissage instable.
- **DQN avec réseau cible** : un réseau en ligne et un réseau cible figé, recopié toutes les 200 étapes par défaut (réglable avec **Période de copie**).

Un bouton **Activer le contrôle manuel** (en-tête) fait apparaître un troisième panneau : vous déplacez le chariot avec les flèches ← et →.

Les deux agents partent de la même graine (environnement et poids initiaux identiques), ce qui permet une comparaison directe.

## Lancer le projet

Depuis la racine du dépôt :

```bash
mise run tp23:web
```

ou directement :

```bash
bun --cwd TP23/web run dev
```

## Commandes

- **Graine** : change l'environnement et l'initialisation des réseaux.
- **Période de copie** : nombre de pas entre deux recopies du réseau en ligne vers le réseau cible (200 par défaut). Ne concerne que le panneau avec réseau cible, et relance uniquement ce panneau.
- **Vitesse** : nombre de pas simulés par seconde. 50 pas/s correspond au temps réel (1 pas = 0,02 s).
- **Pause / Reprendre** et **Recommencer**.

## Détails techniques

- Physique du CartPole identique à Gymnasium (`CartPole-v1`) : [src/rl/cartpole.ts](./src/rl/cartpole.ts).
- Un agent = un Web Worker ([src/rl/agent.worker.ts](./src/rl/agent.worker.ts)), pour que l'entraînement continue même si l'onglet est en arrière-plan.
- Réseau : 2 couches cachées de 64 neurones (ReLU), sortie à 2 valeurs Q (gauche, droite) ([src/rl/agent.ts](./src/rl/agent.ts)).
- Hyperparamètres : γ = 0,99 ; Adam lr = 1e-3 ; batch 64 ; tampon de rejeu 20 000 ; ε de 1 à 0,05 sur 5 000 pas.
- Un épisode s'arrête si le chariot sort des rails (|x| > 2,4) ou si le balai dépasse 12°, ou au bout de 500 pas.
- Contrôle manuel : contrairement à l'agent, qui pousse toujours à gauche ou à droite, le joueur peut ne rien appuyer. Sans touche, le chariot ne reçoit aucune force et le balai tombe.

## Build

```bash
bun --cwd TP23/web run build
bun --cwd TP23/web run lint
```
