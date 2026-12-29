import { useEffect, useRef, useState } from 'react'
import './App.css'
import { DetailCase } from './components/DetailCase'
import { Labyrinthe } from './components/Labyrinthe'
import { Parametres } from './components/Parametres'
import { Statistiques } from './components/Statistiques'
import { CONFIGURATION_DEFAUT, normaliserConfiguration, type Configuration } from './rl/configuration'
import { cheminGourmand, HISTORIQUE_MAX, type Statistique } from './rl/entrainement'
import type { CommandeWorker, Instantane, Rythme } from './rl/messages'

const RYTHME_DEFAUT: Rythme = { vitesse: 10, maximum: false }

export default function App() {
  const workerRef = useRef<Worker | null>(null)
  const [instantane, setInstantane] = useState<Instantane | undefined>()
  const [historique, setHistorique] = useState<Statistique[]>([])
  const [premiers, setPremiers] = useState<Statistique[]>([])
  const [brouillon, setBrouillon] = useState<Configuration>(CONFIGURATION_DEFAUT)
  const [selection, setSelection] = useState<number | undefined>()
  const [afficherGourmand, setAfficherGourmand] = useState(false)
  const [rythme, setRythme] = useState<Rythme>(RYTHME_DEFAUT)

  useEffect(() => {
    const worker = new Worker(new URL('./entrainement.worker.ts', import.meta.url), { type: 'module' })
    workerRef.current = worker
    worker.onmessage = (evenement: MessageEvent<Instantane>) => {
      const snapshot = evenement.data
      setHistorique((precedent) =>
        snapshot.complet ? snapshot.nouveaux : [...precedent, ...snapshot.nouveaux].slice(-HISTORIQUE_MAX),
      )
      setPremiers((precedent) =>
        snapshot.complet ? snapshot.nouveaux.slice(0, 5) : precedent.length < 5 ? [...precedent, ...snapshot.nouveaux].slice(0, 5) : precedent,
      )
      if (snapshot.complet) setBrouillon(normaliserConfiguration(snapshot.configuration))
      setInstantane(snapshot)
    }
    return () => worker.terminate()
  }, [])

  const envoyer = (commande: CommandeWorker) => workerRef.current?.postMessage(commande)

  const changerRythme = (nouveau: Rythme) => {
    setRythme(nouveau)
    envoyer({ type: 'rythme', rythme: nouveau })
  }

  if (!instantane) {
    return (
      <main>
        <p>Chargement de l'agent…</p>
      </main>
    )
  }

  const configuration = instantane.configuration
  const nombreCases = configuration.taille * configuration.taille
  const selectionValide = selection !== undefined && selection < nombreCases ? selection : undefined
  const gourmand = afficherGourmand
    ? cheminGourmand({ taille: configuration.taille, passages: instantane.passages }, instantane.q)
    : undefined

  // En pas à pas, l'agent et son trajet sont ceux de l'épisode réel ; en mode rapide, seul le dernier trajet reste affiché.
  const pasAPas = !rythme.maximum
  const agentAffiche = pasAPas && instantane.cheminEnCours.length > 0 ? instantane.agent : undefined
  const trajet = pasAPas ? instantane.cheminEnCours : instantane.dernierChemin

  return (
    <main>
      <header className="entete">
        <h1>Reinforcement learning dans un labyrinthe</h1>
      </header>

      <div className="grille-principale">
        <section className="carte">
          <div className="entete-labyrinthe">
            <h2>
              Labyrinthe {configuration.taille} × {configuration.taille}
              <span className={instantane.enCours ? 'statut actif' : 'statut'}>
                {instantane.enCours ? 'entraînement en cours' : 'en pause'}
              </span>
            </h2>
            <label className="case-a-cocher">
              <input type="checkbox" checked={afficherGourmand} onChange={(e) => setAfficherGourmand(e.target.checked)} />
              Chemin gourmand (orange)
            </label>
          </div>
          <Labyrinthe
            taille={configuration.taille}
            passages={instantane.passages}
            q={instantane.q}
            selection={selectionValide}
            dernierChemin={trajet}
            cheminGourmand={gourmand}
            agent={agentAffiche}
            onSelectionner={setSelection}
          />
          <p className="aide">
            Cliquez sur une case pour voir les valeurs Q de ses quatre actions. Vert : valeur positive, rouge : valeur
            négative. Trait pointillé bleu : trajet de l'agent. Point bleu : position de l'agent. Flèche : action préférée.
          </p>
          {selectionValide !== undefined ? (
            <DetailCase
              cellule={selectionValide}
              taille={configuration.taille}
              q={instantane.q}
              passages={instantane.passages}
            />
          ) : (
            <p className="aide">Aucune case sélectionnée.</p>
          )}
        </section>

        <Parametres
          brouillon={brouillon}
          enCours={instantane.enCours}
          rythme={rythme}
          onChange={setBrouillon}
          onRythme={changerRythme}
          onAppliquer={() => envoyer({ type: 'appliquer', configuration: normaliserConfiguration(brouillon) })}
          onNouveauLabyrinthe={() =>
            envoyer({ type: 'nouveauLabyrinthe', configuration: normaliserConfiguration(brouillon) })
          }
          onBasculer={() => envoyer({ type: 'definirEnCours', enCours: !instantane.enCours })}
        />

        <Statistiques
          historique={historique}
          premiers={premiers}
          episodes={instantane.episodes}
          epsilon={instantane.epsilon}
          maxPas={configuration.maxPas}
        />
      </div>
    </main>
  )
}
