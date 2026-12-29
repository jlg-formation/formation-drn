import type { EtatSauvegarde } from './entrainement'

const NOM_BASE = 'tp22-labyrinthe'
const MAGASIN = 'etats'
const CLE = 'courant'

function ouvrir(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const requete = indexedDB.open(NOM_BASE, 1)
    requete.onupgradeneeded = () => requete.result.createObjectStore(MAGASIN)
    requete.onsuccess = () => resolve(requete.result)
    requete.onerror = () => reject(requete.error)
  })
}

export async function sauverEtat(etat: EtatSauvegarde): Promise<void> {
  const base = await ouvrir()
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = base.transaction(MAGASIN, 'readwrite')
      transaction.objectStore(MAGASIN).put(etat, CLE)
      transaction.oncomplete = () => resolve()
      transaction.onerror = () => reject(transaction.error)
    })
  } finally {
    base.close()
  }
}

export async function chargerEtat(): Promise<EtatSauvegarde | undefined> {
  const base = await ouvrir()
  try {
    return await new Promise<EtatSauvegarde | undefined>((resolve, reject) => {
      const requete = base.transaction(MAGASIN, 'readonly').objectStore(MAGASIN).get(CLE)
      requete.onsuccess = () => resolve(requete.result as EtatSauvegarde | undefined)
      requete.onerror = () => reject(requete.error)
    })
  } finally {
    base.close()
  }
}
