import { CONFIGURATION_DEFAUT, normaliserConfiguration, type Configuration } from './rl/configuration'
import { Entrainement, type Statistique } from './rl/entrainement'
import type { CommandeWorker, Instantane, Rythme } from './rl/messages'
import { chargerEtat, sauverEtat } from './rl/persistance'

// Le worker n'est pas ralenti quand l'onglet est masqué : l'entraînement continue en arrière-plan.
type ContexteWorker = {
  postMessage: (message: Instantane) => void
  onmessage: ((evenement: MessageEvent<CommandeWorker>) => void) | null
}

const contexte = self as unknown as ContexteWorker

const DUREE_LOT_MS = 30
const INTERVALLE_PUBLICATION_MS = 100
const INTERVALLE_SAUVEGARDE_MS = 5000

let entrainement: Entrainement | undefined
let nouveaux: Statistique[] = []
let boucle: ReturnType<typeof setTimeout> | undefined
let dernierePublication = 0
let dernierSauvegarde = 0
let rythme: Rythme = { vitesse: 10, maximum: false }

function publier(complet: boolean): void {
  if (!entrainement) return
  const e = entrainement
  contexte.postMessage({
    configuration: e.configuration,
    passages: e.labyrinthe.passages,
    q: e.q,
    episodes: e.episodes,
    epsilon: e.epsilon(),
    enCours: e.enCours,
    dernierChemin: e.dernierChemin,
    agent: e.episodeEnCours ? e.cellule : 0,
    cheminEnCours: e.episodeEnCours ? e.chemin : [],
    nouveaux: complet ? e.historique : nouveaux,
    complet,
  })
  nouveaux = []
  dernierePublication = performance.now()
}

async function sauver(): Promise<void> {
  if (!entrainement) return
  dernierSauvegarde = performance.now()
  try {
    await sauverEtat(entrainement.versEtat())
  } catch (erreur) {
    console.error('Sauvegarde impossible', erreur)
  }
}

function avancer(e: Entrainement): void {
  const statistique = e.pasEpisode()
  if (statistique) nouveaux.push(statistique)
}

function lot(e: Entrainement): void {
  const debut = performance.now()
  while (e.enCours && performance.now() - debut < DUREE_LOT_MS) avancer(e)
}

function tick(): void {
  boucle = undefined
  const e = entrainement
  if (!e || !e.enCours) return
  // En mode pas à pas, un seul pas par tick : le délai règle la cadence.
  const cadence = !rythme.maximum
  if (cadence) avancer(e)
  else lot(e)
  if (cadence || performance.now() - dernierePublication >= INTERVALLE_PUBLICATION_MS) publier(false)
  // La sauvegarde n'a lieu qu'entre deux épisodes, pour que la reprise soit exacte.
  if (!e.episodeEnCours && performance.now() - dernierSauvegarde >= INTERVALLE_SAUVEGARDE_MS) void sauver()
  boucle = setTimeout(tick, cadence ? 1000 / rythme.vitesse : 0)
}


// La boucle se relance seule si l'entraînement est en cours, sinon elle s'arrête proprement.
function demarrer(): void {
  if (boucle === undefined) boucle = setTimeout(tick, 0)
}

function nouvelleEtape(): void {
  publier(true)
  void sauver()
  demarrer()
}

function reinitialiser(configuration: Configuration): void {
  entrainement = new Entrainement(normaliserConfiguration(configuration))
  nouvelleEtape()
}

async function initialiser(): Promise<void> {
  try {
    const etat = await chargerEtat()
    entrainement = etat ? Entrainement.restaurer(etat) : new Entrainement(CONFIGURATION_DEFAUT)
  } catch (erreur) {
    console.error('Chargement impossible, nouvelle partie', erreur)
    entrainement = new Entrainement(CONFIGURATION_DEFAUT)
  }
  publier(true)
  demarrer()
}

contexte.onmessage = (evenement) => {
  const commande = evenement.data
  switch (commande.type) {
    case 'appliquer':
      reinitialiser(commande.configuration)
      break
    case 'nouveauLabyrinthe':
      // Une nouvelle graine génère un nouveau labyrinthe et remet l'apprentissage à zéro.
      reinitialiser({
        ...normaliserConfiguration(commande.configuration),
        seed: Math.floor(Math.random() * 4294967296),
      })
      break
    case 'definirEnCours':
      if (entrainement) {
        entrainement.enCours = commande.enCours
        publier(false)
        void sauver()
        demarrer()
      }
      break
    case 'rythme':
      rythme = commande.rythme
      // Un changement de cadence doit prendre effet tout de suite, sans attendre le délai précédent.
      if (boucle !== undefined) {
        clearTimeout(boucle)
        boucle = undefined
      }
      demarrer()
      break
  }
}

void initialiser()
