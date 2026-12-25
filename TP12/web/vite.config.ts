import react from '@vitejs/plugin-react'
import { cpSync, mkdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'

const appDirectory = import.meta.dirname
const modelPath = resolve(appDirectory, '../models/cnn_cifar10.onnx')

export default defineConfig({
  root: appDirectory,
  cacheDir: '../../node_modules/.vite/tp12-web',
  plugins: [
    react(),
    {
      name: 'copy-cifar10-onnx-model',
      configureServer(server) {
        server.middlewares.use('/cnn_cifar10.onnx', (_request, response) => {
          response.setHeader('Content-Type', 'application/octet-stream')
          response.end(readFileSync(modelPath))
        })
      },
      closeBundle() {
        const publicDirectory = resolve(appDirectory, 'dist')
        mkdirSync(publicDirectory, { recursive: true })
        cpSync(modelPath, resolve(publicDirectory, 'cnn_cifar10.onnx'))
      },
    },
  ],
  server: {
    fs: {
      allow: ['../..'],
    },
  },
})
