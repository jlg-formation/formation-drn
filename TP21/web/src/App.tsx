import { useState } from 'react'
import PageConvergence from './PageConvergence.tsx'
import PageExplication from './PageExplication.tsx'
import PageGenerateur from './PageGenerateur.tsx'
import './App.css'

type Vue = 'generateur' | 'convergence' | 'explication'

const VUES: { id: Vue; libelle: string }[] = [
  { id: 'generateur', libelle: 'Générer' },
  { id: 'convergence', libelle: 'Convergence' },
  { id: 'explication', libelle: 'Explication' },
]

export default function App() {
  const [vue, setVue] = useState<Vue>('generateur')

  return (
    <div className="app">
      <nav className="navigation">
        <span className="titre">GAN DRN — chiffres MNIST</span>
        {VUES.map((v) => (
          <button
            key={v.id}
            type="button"
            className={v.id === vue ? 'onglet actif' : 'onglet'}
            onClick={() => setVue(v.id)}
          >
            {v.libelle}
          </button>
        ))}
      </nav>

      <main>
        {vue === 'generateur' && <PageGenerateur />}
        {vue === 'convergence' && <PageConvergence />}
        {vue === 'explication' && <PageExplication />}
      </main>
    </div>
  )
}
