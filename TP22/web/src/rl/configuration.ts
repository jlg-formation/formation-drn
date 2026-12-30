import { POLITIQUES, type Politique } from './politiques'

export type Recompenses = { sortie: number; mur: number; pas: number }

export type Hyperparametres = {
  alpha: number
  gamma: number
  epsilonDebut: number
  epsilonFin: number
  epsilonEpisodes: number
  maxPas: number
}

export type Configuration = Hyperparametres & {
  taille: number
  seed: number
  politique: Politique
  scenarioId: string
  recompenses: Recompenses
  recompensesPersonnalisees: Recompenses
}

export type ScenarioPredefini = {
  id: string
  nom: string
  description: string
  recompenses: Recompenses
}

export const TAILLE_MIN = 4
export const TAILLE_MAX = 15
export const SCENARIO_PERSONNALISE = 'personnalise'

export const SCENARIOS: ScenarioPredefini[] = [
  {
    id: 'fatigue',
    nom: '1. Fatigue seule',
    description: 'Seul le coût de chaque pas guide l’agent. Pas de pénalité pour les murs.',
    recompenses: { sortie: 1, mur: 0, pas: -0.01 },
  },
  {
    id: 'equilibre',
    nom: '2. Équilibré',
    description: 'La sortie attire, les murs et la fatigue repoussent. Scénario par défaut.',
    recompenses: { sortie: 10, mur: -1, pas: -0.1 },
  },
  {
    id: 'murs',
    nom: '3. Murs douloureux',
    description: 'Cogner un mur coûte très cher : l’agent apprend à éviter les bords et les impasses.',
    recompenses: { sortie: 10, mur: -5, pas: -0.05 },
  },
  {
    id: 'sans-fatigue',
    nom: '4. Sans fatigue',
    description: 'Aucun coût par pas : l’agent peut errer longtemps. La limite de pas par épisode est indispensable.',
    recompenses: { sortie: 10, mur: -1, pas: 0 },
  },
]

export const CONFIGURATION_DEFAUT: Configuration = {
  taille: 10,
  seed: 42,
  politique: 'bellman',
  scenarioId: 'equilibre',
  recompenses: { ...SCENARIOS[1].recompenses },
  recompensesPersonnalisees: { ...SCENARIOS[1].recompenses },
  alpha: 0.1,
  gamma: 0.9,
  epsilonDebut: 1,
  epsilonFin: 0.05,
  epsilonEpisodes: 500,
  maxPas: 500,
}

function nombreDans(valeur: number, min: number, max: number, defaut: number): number {
  if (!Number.isFinite(valeur)) return defaut
  return Math.min(max, Math.max(min, valeur))
}

function reelFini(valeur: number): number {
  return Number.isFinite(valeur) ? valeur : 0
}

function normaliserRecompenses(r: Recompenses | undefined, defaut: Recompenses): Recompenses {
  return {
    sortie: reelFini(r?.sortie ?? defaut.sortie),
    mur: reelFini(r?.mur ?? defaut.mur),
    pas: reelFini(r?.pas ?? defaut.pas),
  }
}

export function normaliserConfiguration(configuration: Configuration): Configuration {
  const c = configuration
  const recompenses = normaliserRecompenses(c.recompenses, CONFIGURATION_DEFAUT.recompenses)
  return {
    ...c,
    taille: Math.round(nombreDans(c.taille, TAILLE_MIN, TAILLE_MAX, CONFIGURATION_DEFAUT.taille)),
    seed: Math.round(nombreDans(c.seed, 0, 4294967295, CONFIGURATION_DEFAUT.seed)),
    politique: POLITIQUES.some((p) => p.id === c.politique) ? c.politique : CONFIGURATION_DEFAUT.politique,
    recompenses,
    recompensesPersonnalisees: normaliserRecompenses(
      c.recompensesPersonnalisees,
      c.scenarioId === SCENARIO_PERSONNALISE ? recompenses : CONFIGURATION_DEFAUT.recompensesPersonnalisees,
    ),
    alpha: nombreDans(c.alpha, 0.001, 1, CONFIGURATION_DEFAUT.alpha),
    gamma: nombreDans(c.gamma, 0, 1, CONFIGURATION_DEFAUT.gamma),
    epsilonDebut: nombreDans(c.epsilonDebut, 0, 1, CONFIGURATION_DEFAUT.epsilonDebut),
    epsilonFin: nombreDans(c.epsilonFin, 0, 1, CONFIGURATION_DEFAUT.epsilonFin),
    epsilonEpisodes: Math.round(nombreDans(c.epsilonEpisodes, 0, 1_000_000, CONFIGURATION_DEFAUT.epsilonEpisodes)),
    maxPas: Math.round(nombreDans(c.maxPas, 1, 100_000, CONFIGURATION_DEFAUT.maxPas)),
  }
}
