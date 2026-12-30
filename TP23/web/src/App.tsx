import { useEffect, useState } from 'react'
import { PanneauAgent } from './components/PanneauAgent'
import { PanneauManuel } from './components/PanneauManuel'
import './App.css'

const GRAINE_DEFAUT = 42
const VITESSE_DEFAUT = 50
const FREQUENCE_CIBLE_DEFAUT = 200

export default function App() {
  const [graine, setGraine] = useState(GRAINE_DEFAUT)
  const [vitesse, setVitesse] = useState(VITESSE_DEFAUT)
  const [frequenceCible, setFrequenceCible] = useState(FREQUENCE_CIBLE_DEFAUT)
  const [enCours, setEnCours] = useState(false)
  const [session, setSession] = useState(0)
  const [manuelActif, setManuelActif] = useState(false)
  const [ongletVisible, setOngletVisible] = useState(!document.hidden)

  // Onglet masqué : l'entraînement se met en pause, sans changer le bouton de l'utilisateur.
  useEffect(() => {
    const surChangement = () => setOngletVisible(!document.hidden)
    document.addEventListener('visibilitychange', surChangement)
    return () => document.removeEventListener('visibilitychange', surChangement)
  }, [])
  const entrainementActif = enCours && ongletVisible

  return (
    <main className="application">
      <header className="entete">
        <h1>Atelier DQN : CartPole</h1>
        <p>Pousser le chariot pour garder le balai debout. Les deux agents partent de la même graine.</p>
      </header>

      <section className="commandes" aria-label="Commandes">
        <label>
          Graine
          <input
            type="number"
            value={graine}
            onChange={(e) => setGraine(Number(e.target.value) || 0)}
          />
        </label>
        <label>
          Période de copie (pas)
          <input
            type="number"
            min={1}
            value={frequenceCible}
            onChange={(e) => setFrequenceCible(Math.max(1, Math.floor(Number(e.target.value)) || 1))}
          />
        </label>
        <label>
          Vitesse : {vitesse} pas/s
          <input
            type="range"
            min={1}
            max={1000}
            value={vitesse}
            onChange={(e) => setVitesse(Number(e.target.value))}
          />
        </label>
        <button type="button" onClick={() => setEnCours((v) => !v)}>
          {enCours ? 'Pause' : 'Reprendre'}
        </button>
        <button
          type="button"
          onClick={() => {
            setSession((s) => s + 1)
            setEnCours(true)
          }}
        >
          Recommencer
        </button>
        <button type="button" aria-pressed={manuelActif} onClick={() => setManuelActif((a) => !a)}>
          {manuelActif ? 'Désactiver le contrôle manuel' : 'Activer le contrôle manuel'}
        </button>
      </section>

      <div className="panneaux">
        <PanneauAgent
          titre="DQN simple"
          description="Un seul réseau : la cible du calcul d'erreur vient du réseau qu'on est en train de modifier. Les valeurs ont tendance à se dérégler et à osciller."
          couleur="#2563eb"
          cible={false}
          graine={graine}
          vitesse={vitesse}
          enCours={entrainementActif}
          session={session}
        />
        <PanneauAgent
          titre="DQN avec réseau cible"
          description={`Deux réseaux : un réseau en ligne, appris à chaque pas, et un réseau cible figé, recopié toutes les ${frequenceCible} étapes. La cible reste stable, l'apprentissage converge mieux.`}
          couleur="#16a34a"
          cible={true}
          graine={graine}
          vitesse={vitesse}
          enCours={entrainementActif}
          session={session}
          frequenceCible={frequenceCible}
        />
        {manuelActif && <PanneauManuel />}
      </div>
    </main>
  )
}
