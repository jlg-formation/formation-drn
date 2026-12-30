// Le worker publie cet instantané à chaque cycle. Les valeurs Q servent à afficher ce que l'agent « pense ».
export type Instantane = {
  type: 'etat'
  x: number
  theta: number
  q: [number, number]
  action: number
  episode: number
  pas: number
  epsilon: number
  dernierePerte: number
  enCours: boolean
}

export type EpisodeTermine = {
  type: 'episode'
  episode: number
  longueur: number
}

export type MessageWorker = Instantane | EpisodeTermine

export type CommandeWorker =
  | { type: 'demarrer'; cible: boolean; graine: number; vitesse: number; frequenceCible: number }
  | { type: 'vitesse'; vitesse: number }
  | { type: 'pause'; enCours: boolean }
