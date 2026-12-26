export const MEAN = 0.1307
export const STD = 0.3081

const DIGIT_SIZE = 20
const INK_THRESHOLD = 40

// Reproduit le prétraitement de MNIST : recadrage sur le tracé, mise à l'échelle
// du côté le plus long, puis centrage par centre de masse dans un carré de 28×28.
export function preprocessDrawing(canvas: HTMLCanvasElement, inputSize: number): Float32Array | null {
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('Canvas 2D indisponible.')
  const { width, height } = canvas
  const pixels = context.getImageData(0, 0, width, height).data

  let left = width
  let top = height
  let right = -1
  let bottom = -1
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (pixels[(y * width + x) * 4] > INK_THRESHOLD) {
        left = Math.min(left, x)
        right = Math.max(right, x)
        top = Math.min(top, y)
        bottom = Math.max(bottom, y)
      }
    }
  }
  if (right < 0) return null

  const boxWidth = right - left + 1
  const boxHeight = bottom - top + 1
  const scale = DIGIT_SIZE / Math.max(boxWidth, boxHeight)
  const digitWidth = Math.max(1, Math.round(boxWidth * scale))
  const digitHeight = Math.max(1, Math.round(boxHeight * scale))

  const digitCanvas = document.createElement('canvas')
  digitCanvas.width = digitWidth
  digitCanvas.height = digitHeight
  const digitContext = digitCanvas.getContext('2d', { willReadFrequently: true })
  if (!digitContext) throw new Error('Canvas 2D indisponible.')
  digitContext.imageSmoothingQuality = 'high'
  digitContext.drawImage(canvas, left, top, boxWidth, boxHeight, 0, 0, digitWidth, digitHeight)
  const digitPixels = digitContext.getImageData(0, 0, digitWidth, digitHeight).data

  const frame = new Float32Array(inputSize * inputSize)
  const offsetX = Math.floor((inputSize - digitWidth) / 2)
  const offsetY = Math.floor((inputSize - digitHeight) / 2)
  for (let y = 0; y < digitHeight; y++) {
    for (let x = 0; x < digitWidth; x++) {
      frame[(offsetY + y) * inputSize + offsetX + x] = digitPixels[(y * digitWidth + x) * 4] / 255
    }
  }

  let mass = 0
  let sumX = 0
  let sumY = 0
  for (let y = 0; y < inputSize; y++) {
    for (let x = 0; x < inputSize; x++) {
      const value = frame[y * inputSize + x]
      mass += value
      sumX += value * x
      sumY += value * y
    }
  }
  if (mass === 0) return null

  const centre = (inputSize - 1) / 2
  const shiftX = Math.round(centre - sumX / mass)
  const shiftY = Math.round(centre - sumY / mass)

  const input = new Float32Array(inputSize * inputSize).fill(-MEAN / STD)
  for (let y = 0; y < inputSize; y++) {
    for (let x = 0; x < inputSize; x++) {
      const targetX = x + shiftX
      const targetY = y + shiftY
      if (targetX < 0 || targetX >= inputSize || targetY < 0 || targetY >= inputSize) continue
      input[targetY * inputSize + targetX] = (frame[y * inputSize + x] - MEAN) / STD
    }
  }
  return input
}
