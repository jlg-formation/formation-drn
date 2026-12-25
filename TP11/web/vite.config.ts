import react from '@vitejs/plugin-react'
import { cpSync, mkdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'

const appDirectory = import.meta.dirname
const modelPath = resolve(appDirectory, '../models/cnn_mnist.onnx')

export default defineConfig({
  root: appDirectory,
  cacheDir: '../../node_modules/.vite/tp11-web',
  plugins: [
    react(),
    {
      name: 'copy-mnist-onnx-model',
      configureServer(server) {
        server.middlewares.use('/cnn_mnist.onnx', (_request, response) => {
          response.setHeader('Content-Type', 'application/octet-stream')
          response.end(readFileSync(modelPath))
        })
      },
      closeBundle() {
        const publicDirectory = resolve(appDirectory, 'dist')
        mkdirSync(publicDirectory, { recursive: true })
        cpSync(modelPath, resolve(publicDirectory, 'cnn_mnist.onnx'))
      },
    },
  ],
  publicDir: false,
  server: {
    fs: {
      allow: ['../..'],
    },
  },
})
