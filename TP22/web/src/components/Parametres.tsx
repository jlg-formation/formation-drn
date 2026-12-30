import { POLITIQUES, type Politique } from '../rl/politiques'
import { SCENARIOS, SCENARIO_PERSONNALISE, TAILLE_MAX, TAILLE_MIN, type Configuration, type Recompenses } from '../rl/configuration'
import type { Rythme } from '../rl/messages'

type Props = {
  brouillon: Configuration
  enCours: boolean
  rythme: Rythme
  onChange: (brouillon: Configuration) => void
  onRythme: (rythme: Rythme) => void
  onAppliquer: () => void
  onBasculer: () => void
}

function lireNombre(valeur: string): number {
  return valeur === '' ? Number.NaN : Number(valeur)
}

export function Parametres({
  brouillon,
  enCours,
  rythme,
  onChange,
  onRythme,
  onAppliquer,
  onBasculer,
}: Props) {
  const estPersonnalise = brouillon.scenarioId === SCENARIO_PERSONNALISE

  const modifierRecompense = (cle: keyof Recompenses, valeur: string) => {
    const recompenses = { ...brouillon.recompenses, [cle]: lireNombre(valeur) }
    onChange({ ...brouillon, recompenses, recompensesPersonnalisees: recompenses })
  }

  const choisirScenario = (id: string) => {
    const predefini = SCENARIOS.find((s) => s.id === id)
    if (!predefini) {
      onChange({
        ...brouillon,
        scenarioId: SCENARIO_PERSONNALISE,
        recompenses: { ...brouillon.recompensesPersonnalisees },
      })
      return
    }
    onChange({ ...brouillon, scenarioId: id, recompenses: { ...predefini.recompenses } })
  }

  const modifierHyper = (cle: keyof Configuration, valeur: string) => {
    onChange({ ...brouillon, [cle]: lireNombre(valeur) })
  }

  return (
    <section className="carte parametres">
      <h2>Paramètres</h2>

      <div className="grille-champs">
        <label>
          Taille (4 à {TAILLE_MAX})
          <input
            type="number"
            min={TAILLE_MIN}
            max={TAILLE_MAX}
            value={brouillon.taille}
            onChange={(e) => modifierHyper('taille', e.target.value)}
          />
        </label>
        <label>
          Graine (seed)
          <input
            type="number"
            min={0}
            max={4294967295}
            value={brouillon.seed}
            onChange={(e) => modifierHyper('seed', e.target.value)}
          />
        </label>
      </div>

      <label className="pleine">
        Politique de l'agent
        <select value={brouillon.politique} onChange={(e) => onChange({ ...brouillon, politique: e.target.value as Politique })}>
          {POLITIQUES.map((p) => (
            <option key={p.id} value={p.id}>
              {p.nom}
            </option>
          ))}
        </select>
      </label>
      <p className="aide">{POLITIQUES.find((p) => p.id === brouillon.politique)?.description}</p>

      <label className="pleine">
        Scénario de récompenses
        <select value={brouillon.scenarioId} onChange={(e) => choisirScenario(e.target.value)}>
          {SCENARIOS.map((s) => (
            <option key={s.id} value={s.id}>
              {s.nom}
            </option>
          ))}
          <option value={SCENARIO_PERSONNALISE}>5. Personnalisé</option>
        </select>
      </label>
      <p className="aide">
        {SCENARIOS.find((s) => s.id === brouillon.scenarioId)?.description ??
          'Scénario personnalisé : les trois valeurs ci-dessous sont les vôtres.'}
      </p>

      <div className="grille-champs trois">
        <label>
          Sortie
          <input type="number" step="any" disabled={!estPersonnalise} value={brouillon.recompenses.sortie} onChange={(e) => modifierRecompense('sortie', e.target.value)} />
        </label>
        <label>
          Mur
          <input type="number" step="any" disabled={!estPersonnalise} value={brouillon.recompenses.mur} onChange={(e) => modifierRecompense('mur', e.target.value)} />
        </label>
        <label>
          Pas (fatigue)
          <input type="number" step="any" disabled={!estPersonnalise} value={brouillon.recompenses.pas} onChange={(e) => modifierRecompense('pas', e.target.value)} />
        </label>
      </div>

      <h3>Apprentissage</h3>
      <div className="grille-champs trois apprentissage">
        <label title="Taux d'apprentissage">
          α appr.
          <input type="number" step="0.01" min={0.001} max={1} value={brouillon.alpha} onChange={(e) => modifierHyper('alpha', e.target.value)} />
        </label>
        <label title="Facteur d'escompte">
          γ escompte
          <input type="number" step="0.05" min={0} max={1} value={brouillon.gamma} onChange={(e) => modifierHyper('gamma', e.target.value)} />
        </label>
        <label title="Limite de pas par épisode">
          Pas max / ép.
          <input type="number" min={1} value={brouillon.maxPas} onChange={(e) => modifierHyper('maxPas', e.target.value)} />
        </label>
        <label title="ε de départ">
          ε début
          <input type="number" step="0.05" min={0} max={1} value={brouillon.epsilonDebut} onChange={(e) => modifierHyper('epsilonDebut', e.target.value)} />
        </label>
        <label title="ε d'arrivée">
          ε fin
          <input type="number" step="0.01" min={0} max={1} value={brouillon.epsilonFin} onChange={(e) => modifierHyper('epsilonFin', e.target.value)} />
        </label>
        <label title="Épisodes de décroissance de ε">
          ε décr. (ép.)
          <input type="number" min={0} value={brouillon.epsilonEpisodes} onChange={(e) => modifierHyper('epsilonEpisodes', e.target.value)} />
        </label>
      </div>

      <h3>Rythme de l'agent</h3>
      <div className="ligne-vitesse">
        <span>Vitesse : {rythme.maximum ? 'maximum' : `${rythme.vitesse} pas/s`}</span>
        <div className="rangee-vitesse">
          <input
            type="range"
            className="curseur-vitesse"
            aria-label="Vitesse en pas par seconde"
            min={1}
            max={30}
            step={1}
            value={rythme.vitesse}
            disabled={rythme.maximum}
            style={{ '--pct': (rythme.vitesse - 1) / (30 - 1) } as React.CSSProperties}
            onChange={(e) => onRythme({ ...rythme, vitesse: Number(e.target.value) })}
          />
          <label className="case-a-cocher">
            <input
              type="checkbox"
              checked={rythme.maximum}
              onChange={(e) => onRythme({ ...rythme, maximum: e.target.checked })}
            />
            Maximum
          </label>
        </div>
      </div>
      <div className="actions-bouton">
        <button type="button" className="principal" onClick={onAppliquer}>
          Appliquer et réinitialiser
        </button>
        <button type="button" onClick={onBasculer}>
          {enCours ? 'Mettre en pause' : 'Reprendre'}
        </button>
      </div>
    </section>
  )
}
