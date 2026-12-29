import react from '@vitejs/plugin-react'
import { cpSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'

const appDirectory = import.meta.dirname
const modelPath = resolve(appDirectory, '../models/generateur-gan.onnx')

export default defineConfig({
  root: appDirectory,
  cacheDir: '../../node_modules/.vite/tp21-web',
  plugins: [
    react(),
    {
      name: 'serve-generateur-onnx-model',
      configureServer(server) {
        server.middlewares.use('/generateur-gan.onnx', (_request, response) => {
          if (!existsSync(modelPath)) {
            response.statusCode = 404
            response.end('modèle introuvable : lancez mise run tp21:train')
            return
          }
          response.setHeader('Content-Type', 'application/octet-stream')
          response.end(readFileSync(modelPath))
        })
      },
      closeBundle() {
        if (!existsSync(modelPath)) return
        const publicDirectory = resolve(appDirectory, 'dist')
        mkdirSync(publicDirectory, { recursive: true })
        cpSync(modelPath, resolve(publicDirectory, 'generateur-gan.onnx'))
      },
    },
  ],
})
