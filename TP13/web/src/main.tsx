import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import PageExplication from './PageExplication.tsx'

const page = window.location.pathname.replace(/\/+$/, '') === '/app' ? <App /> : <PageExplication />

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {page}
  </StrictMode>,
)
