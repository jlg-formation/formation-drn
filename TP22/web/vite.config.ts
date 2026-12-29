import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const appDirectory = import.meta.dirname

export default defineConfig({
  root: appDirectory,
  cacheDir: '../../node_modules/.vite/tp22-web',
  plugins: [react()],
})
