import { useEffect, useMemo, useState, type CSSProperties } from 'react'
import './App.css'

type Page = '1d' | '2d' | 'pooling' | 'transpose'
type Matrix = number[][]

const signal = [2, 1, 3, 0, 4, 2, 5, 1, 3, 2]
const kernel1d = [1, -2, 3]
const image: Matrix = [
  [1, 0, 2, 3, 1, 2, 0],
  [4, 1, 0, 2, 3, 1, 2],
  [2, 3, 1, 0, 4, 2, 1],
  [0, 2, 4, 1, 2, 3, 0],
  [3, 1, 2, 4, 0, 1, 3],
  [2, 4, 0, 1, 3, 2, 4],
  [1, 2, 3, 0, 2, 4, 1],
]

const initialKernel: Matrix = [
  [1, 0, -1],
  [1, 0, -1],
  [1, 0, -1],
]

const pageInfo: Record<Page, { label: string; title: string; subtitle: string }> = {
  '1d': {
    label: '01 · CONVOLUTION 1D',
    title: 'Un filtre, un signal.',
    subtitle: 'Faites glisser le filtre et suivez chaque somme pondérée.',
  },
  '2d': {
    label: '02 · CONVOLUTION 2D',
    title: 'Un filtre sur une image.',
    subtitle: 'Parcourez l’image et observez la feature map se construire.',
  },
  pooling: {
    label: '03 · POOLING',
    title: 'Résumer une région.',
    subtitle: 'Comparez le maximum et la moyenne sur chaque fenêtre.',
  },
  transpose: {
    label: '04 · CONVOLUTION TRANSPOSÉE',
    title: 'Étendre la représentation.',
    subtitle: 'Chaque pixel d’entrée dépose une copie pondérée du kernel sur la sortie, qui se construit pas à pas.',
  },
}

function outputSize(size: number, kernel: number, stride: number, padding: number, dilation: number) {
  return Math.max(0, Math.floor((size + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1)
}

function padMatrix(input: Matrix, padding: number): Matrix {
  const rows = input.length
  const cols = input[0]?.length ?? 0
  return Array.from({ length: rows + 2 * padding }, (_, y) =>
    Array.from({ length: cols + 2 * padding }, (_, x) => {
      const sourceY = y - padding
      const sourceX = x - padding
      return sourceY >= 0 && sourceY < rows && sourceX >= 0 && sourceX < cols ? input[sourceY][sourceX] : 0
    }),
  )
}

function convolution2d(
  input: Matrix,
  weights: Matrix,
  stride: number,
  padding: number,
  dilation: number,
): Matrix {
  const rows = input.length
  const cols = input[0]?.length ?? 0
  const kh = weights.length
  const kw = weights[0]?.length ?? 0
  const outRows = outputSize(rows, kh, stride, padding, dilation)
  const outCols = outputSize(cols, kw, stride, padding, dilation)
  return Array.from({ length: outRows }, (_, oy) =>
    Array.from({ length: outCols }, (_, ox) => {
      let sum = 0
      for (let ky = 0; ky < kh; ky++) {
        for (let kx = 0; kx < kw; kx++) {
          const iy = oy * stride + ky * dilation - padding
          const ix = ox * stride + kx * dilation - padding
          if (iy >= 0 && iy < rows && ix >= 0 && ix < cols) sum += input[iy][ix] * weights[ky][kx]
        }
      }
      return sum
    }),
  )
}

function formatNumber(value: number) {
  return Number.isInteger(value) ? String(value) : value.toFixed(2).replace(/\.?0+$/, '')
}

function gridStyle(columns: number) {
  // --cols permet au CSS de dimensionner la police des cellules selon la largeur réelle de la grille.
  return { gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`, '--cols': columns } as CSSProperties
}

function MatrixGrid({
  values,
  active,
  kernelSize,
  dilation = 1,
  padding = 0,
  className = '',
}: {
  values: Matrix
  active?: [number, number, number, number] | null
  kernelSize?: number
  dilation?: number
  padding?: number
  className?: string
}) {
  return (
    <div className={`matrix-grid ${className}`} style={gridStyle(values[0]?.length ?? 1)}>
      {values.flatMap((row, y) =>
        row.map((value, x) => {
          const inKernel = active
            ? Array.from({ length: kernelSize ?? 1 }, (_, index) => active[0] + index * dilation).includes(y) &&
              Array.from({ length: kernelSize ?? 1 }, (_, index) => active[1] + index * dilation).includes(x)
            : false
          const isActive = active ? y === active[0] && x === active[1] : false
          const isPadding = padding > 0 &&
            (y < padding || x < padding || y >= values.length - padding || x >= row.length - padding)
          return (
            <div
              className={`matrix-cell ${isPadding ? 'padding-cell' : ''} ${inKernel ? 'in-kernel' : ''} ${isActive ? 'active-cell' : ''}`}
              key={`${y}-${x}`}
            >
              {formatNumber(value)}
            </div>
          )
        }),
      )}
    </div>
  )
}

function FeatureMap({
  values,
  position,
  completed,
  label = 'FEATURE MAP',
}: {
  values: Matrix
  position: number
  completed: boolean
  label?: string
}) {
  const columns = values[0]?.length ?? 1
  return (
    <div className="feature-wrap">
      <p className="mini-label">{label}</p>
      <div className="matrix-grid feature-grid" style={gridStyle(columns)}>
        {values.flatMap((row, y) =>
          row.map((value, x) => {
            const index = y * columns + x
            const filled = index <= position && completed
            return (
              <div className={`matrix-cell feature-cell ${filled ? 'filled-cell' : ''} ${index === position ? 'active-feature' : ''}`} key={`${y}-${x}`}>
                {filled ? formatNumber(value) : '·'}
              </div>
            )
          }),
        )}
      </div>
    </div>
  )
}

function RangeControl({ label, value, min, max, onChange, hideValue = false }: { label: string; value: number; min: number; max: number; onChange: (value: number) => void; hideValue?: boolean }) {
  return (
    <label className="range-control">
      <span>{label} {!hideValue && <strong>{value}</strong>}</span>
      <input type="range" min={min} max={max} value={value} onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  )
}

function ParameterControls({
  stride,
  padding,
  dilation,
  setStride,
  setPadding,
  setDilation,
}: {
  stride: number
  padding: number
  dilation: number
  setStride: (value: number) => void
  setPadding: (value: number) => void
  setDilation: (value: number) => void
}) {
  return (
    <div className="controls-row">
      <RangeControl label="Stride" value={stride} min={1} max={3} onChange={setStride} />
      <RangeControl label="Padding" value={padding} min={0} max={2} onChange={setPadding} />
      <RangeControl label="Dilatation" value={dilation} min={1} max={3} onChange={setDilation} />
    </div>
  )
}

function formatTerm(pixel: number, weight: number) {
  return weight < 0 ? `${pixel}×(${weight})` : `${pixel}×${weight}`
}

function Calculation({ terms, result }: { terms: string[]; result: number }) {
  return (
    <div className="calculation-card">
      <p className="mini-label">SOMME PONDÉRÉE</p>
      <p className="calculation-expression">{terms.length ? terms.join(' + ') : '0'}</p>
      <p className="calculation-result">= {formatNumber(result)}</p>
    </div>
  )
}

function App() {
  const [page, setPage] = useState<Page>('1d')
  const [position1d, setPosition1d] = useState(0)
  const [position2d, setPosition2d] = useState(0)
  const [kernelSize, setKernelSize] = useState(3)
  const [kernel, setKernel] = useState<Matrix>(initialKernel)
  const [stride, setStride] = useState(1)
  const [padding, setPadding] = useState(0)
  const [dilation, setDilation] = useState(1)
  const [poolSize, setPoolSize] = useState(2)
  const [poolStride, setPoolStride] = useState(2)
  const [poolMode, setPoolMode] = useState<'max' | 'average'>('max')
  const [playing, setPlaying] = useState(false)

  const activePage = pageInfo[page]
  const input2d = useMemo(() => image, [])
  const paddedInput2d = useMemo(() => padMatrix(input2d, padding), [input2d, padding])
  const resizedKernel = useMemo(
    () => Array.from({ length: kernelSize }, (_, y) =>
      Array.from({ length: kernelSize }, (_, x) => kernel[y]?.[x] ?? (y === x ? 1 : 0)),
    ),
    [kernel, kernelSize],
  )
  const result1d = useMemo(
    () => Array.from({ length: outputSize(signal.length, kernel1d.length, stride, padding, dilation) }, (_, outIndex) => {
      let sum = 0
      for (let k = 0; k < kernel1d.length; k++) {
        const index = outIndex * stride + k * dilation - padding
        if (index >= 0 && index < signal.length) sum += signal[index] * kernel1d[k]
      }
      return sum
    }),
    [stride, padding, dilation],
  )
  const result2d = useMemo(() => convolution2d(input2d, resizedKernel, stride, padding, dilation), [input2d, resizedKernel, stride, padding, dilation])
  const safePosition1d = Math.min(position1d, Math.max(0, result1d.length - 1))
  const safePosition2d = Math.min(position2d, Math.max(0, result2d.length * (result2d[0]?.length ?? 0) - 1))
  const outCols = result2d[0]?.length ?? 0
  const activeRow = outCols ? Math.floor(safePosition2d / outCols) : 0
  const activeCol = outCols ? safePosition2d % outCols : 0
  const activeInputRow = activeRow * stride
  const activeInputCol = activeCol * stride
  const terms2d: string[] = []
  for (let ky = 0; ky < resizedKernel.length; ky++) {
    for (let kx = 0; kx < resizedKernel[ky].length; kx++) {
      const iy = activeInputRow + ky * dilation
      const ix = activeInputCol + kx * dilation
      const pixel = paddedInput2d[iy]?.[ix] ?? 0
      terms2d.push(formatTerm(pixel, resizedKernel[ky][kx]))
    }
  }
  const activeTerms1d = kernel1d.map((weight, k) => {
    const index = safePosition1d * stride + k * dilation - padding
    const inputValue = index >= 0 && index < signal.length ? signal[index] : 0
    return formatTerm(inputValue, weight)
  })
  const pooling = useMemo(() => {
    const rows = outputSize(input2d.length, poolSize, poolStride, 0, 1)
    const cols = outputSize(input2d[0].length, poolSize, poolStride, 0, 1)
    return Array.from({ length: rows }, (_, y) =>
      Array.from({ length: cols }, (_, x) => {
        const values = Array.from({ length: poolSize * poolSize }, (_, i) => input2d[y * poolStride + Math.floor(i / poolSize)][x * poolStride + (i % poolSize)])
        return poolMode === 'max' ? Math.max(...values) : values.reduce((sum, value) => sum + value, 0) / values.length
      }),
    )
  }, [input2d, poolSize, poolStride, poolMode])
  const poolPositions = pooling.length * (pooling[0]?.length ?? 0)
  const safePoolPosition = Math.min(position2d, Math.max(0, poolPositions - 1))

  // Stride fixé à 1 : pas d'insertion de zéros, l'entrée transposée est l'image d'entrée.
  // Résultat final identique à une corrélation avec le noyau retourné (forme "gather").
  const transposedResult = useMemo(() => {
    const flippedKernel = [...resizedKernel].reverse().map((row) => [...row].reverse())
    return convolution2d(input2d, flippedKernel, 1, kernelSize - 1, 1)
  }, [input2d, resizedKernel, kernelSize])
  const transposeCols = transposedResult[0]?.length ?? 0
  const transposeInputSteps = input2d.length * (input2d[0]?.length ?? 0)
  // Une position de plus que les pixels d'entrée : la sortie complète, sans ombre.
  const transposeSteps = transposeInputSteps + 1
  const transposeStep = Math.min(position2d, transposeSteps - 1)
  const isFinal = transposeStep >= transposeInputSteps
  const sourceIndex = Math.min(transposeStep, transposeInputSteps - 1)
  const sourceRow = Math.floor(sourceIndex / input2d[0].length)
  const sourceCol = sourceIndex % input2d[0].length
  const sourceValue = input2d[sourceRow][sourceCol]
  // Forme "scatter" : chaque pixel d'entrée dépose v × kernel sur la sortie, jusqu'à l'étape courante.
  const { accumulated, touched } = useMemo(() => {
    const accumulated = transposedResult.map((row) => row.map(() => 0))
    const touched = transposedResult.map((row) => row.map(() => false))
    for (let step = 0; step <= sourceIndex; step++) {
      const iy = Math.floor(step / input2d[0].length)
      const ix = step % input2d[0].length
      const value = input2d[iy][ix]
      resizedKernel.forEach((row, ky) => row.forEach((weight, kx) => {
        accumulated[iy + ky][ix + kx] += value * weight
        touched[iy + ky][ix + kx] = true
      }))
    }
    return { accumulated, touched }
  }, [input2d, resizedKernel, transposedResult, sourceIndex])

  useEffect(() => {
    if (!playing) return
    if (transposeStep >= transposeSteps - 1) {
      setPlaying(false)
      return
    }
    const timer = window.setTimeout(() => setPosition2d(transposeStep + 1), 350)
    return () => window.clearTimeout(timer)
  }, [playing, transposeStep, transposeSteps])

  const switchPage = (next: Page) => {
    setPage(next)
    setPosition2d(0)
    setPlaying(false)
  }
  const changeKernelSize = (size: number) => {
    setKernelSize(size)
    setKernel(Array.from({ length: size }, (_, y) => Array.from({ length: size }, (_, x) => kernel[y]?.[x] ?? (y === x ? 1 : 0))))
    setPosition2d(0)
  }
  const updateKernelValue = (row: number, col: number, value: number) => {
    setKernel((current) => current.map((line, y) => line.map((weight, x) => y === row && x === col ? value : weight)))
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); switchPage('1d') }}>
          <span className="brand-mark">10</span><span>Atelier<span className="brand-light"> CNN</span></span>
        </a>
        <nav className="tabs" aria-label="Visualisations">
          {(Object.keys(pageInfo) as Page[]).map((key) => (
            <button type="button" className={`tab ${page === key ? 'selected-tab' : ''}`} onClick={() => switchPage(key)} key={key}>
              <span className="tab-index">{pageInfo[key].label.slice(0, 2)}</span>
              <span>{pageInfo[key].label.split(' · ')[1]}</span>
            </button>
          ))}
        </nav>
        <span className="header-note"><span className="status-dot ready" /> TP interactif</span>
      </aside>

      <div className="content-area">
        <section className="intro">
          <h1>{activePage.title}</h1>
          <p className="subtitle">{activePage.subtitle}</p>
        </section>

      {page === '1d' && (
        <section className="panel lesson-panel">
          <div className="convolution-1d-layout">
            <section className="input-zone-1d" aria-label="Entrées de la convolution">
              <div className="signal-setup signal-setup-1d">
                <div className="sequence-block"><span className="mini-label">SIGNAL D’ENTRÉE x</span><div className="sequence">{Array.from({ length: padding }, (_, index) => <span className={`sequence-cell padding-value ${Array.from({ length: kernel1d.length }, (_, k) => safePosition1d * stride + k * dilation).includes(index) ? 'window-cell' : ''}`} key={`left-${index}`}>0</span>)}{signal.map((value, index) => { const paddedIndex = index + padding; const sampled = Array.from({ length: kernel1d.length }, (_, k) => safePosition1d * stride + k * dilation).includes(paddedIndex); return <span className={`sequence-cell ${sampled ? 'window-cell' : ''}`} key={index}>{value}</span> })}{Array.from({ length: padding }, (_, index) => { const paddedIndex = signal.length + padding + index; const sampled = Array.from({ length: kernel1d.length }, (_, k) => safePosition1d * stride + k * dilation).includes(paddedIndex); return <span className={`sequence-cell padding-value ${sampled ? 'window-cell' : ''}`} key={`right-${index}`}>0</span> })}</div></div>
                <div className="sequence-block"><span className="mini-label">FILTRE (KERNEL) w</span><div className="sequence kernel-sequence">{kernel1d.map((value, index) => <span className="sequence-cell" key={index}>{value}</span>)}</div></div>
              </div>
              <ParameterControls stride={stride} padding={padding} dilation={dilation} setStride={(value) => { setStride(value); setPosition1d(0) }} setPadding={(value) => { setPadding(value); setPosition1d(0) }} setDilation={(value) => { setDilation(value); setPosition1d(0) }} />
            </section>
            <section className="output-zone-1d" aria-label="Sortie de la convolution">
              <div className="visual-row visual-row-1d">
                <div className="visual-main">
                  <div className="position-heading"><span>POSITION {safePosition1d + 1} / {result1d.length}</span></div>
                  <RangeControl label="" value={safePosition1d} min={0} max={Math.max(0, result1d.length - 1)} onChange={setPosition1d} />
                  <div className="calculation-spacer-1d">
                    <Calculation terms={activeTerms1d} result={result1d[safePosition1d] ?? 0} />
                  </div>
                  <FeatureMap values={[result1d]} position={safePosition1d} completed />
                </div>
              </div>
            </section>
            <div className="fact-grid">
              <InfoCard title="Formule générale" body="zⱼ = b + Σ wᵢ · xⱼ₊ᵢ₋₁" detail="Les mêmes poids s’appliquent à chaque fenêtre." />
              <InfoCard title="Dans notre exemple" body={`N = ${signal.length} · K = ${kernel1d.length} · biais = 0`} detail={`Sortie : ${result1d.length} valeur(s) · stride ${stride} · padding ${padding} · dilatation ${dilation}.`} />
              <InfoCard title="Précision importante" body="Le filtre n’est pas retourné." detail="En CNN, on calcule généralement une corrélation croisée." />
            </div>
          </div>
        </section>
      )}

      {page === '2d' && (
        <section className="panel lesson-panel lesson-panel-2d">
          <div className="size-picker"><span className="mini-label">TAILLE DU KERNEL</span>{[3, 4, 5, 6].map((size) => <button type="button" className={`choice-button ${kernelSize === size ? 'active-choice' : ''}`} onClick={() => changeKernelSize(size)} key={size}>{size}×{size}</button>)}</div>
          <ParameterControls stride={stride} padding={padding} dilation={dilation} setStride={(value) => { setStride(value); setPosition2d(0) }} setPadding={(value) => { setPadding(value); setPosition2d(0) }} setDilation={(value) => { setDilation(value); setPosition2d(0) }} />
          <div className="visual-row matrix-visual-row">
            <div className="matrix-block"><div className="block-heading"><span className="mini-label">{padding > 0 ? `IMAGE + PADDING · ${paddedInput2d.length}×${paddedInput2d[0]?.length ?? 0}` : 'IMAGE D’ENTRÉE · 7×7'}</span><span className="legend"><i /> KERNEL ACTIF</span></div><MatrixGrid values={paddedInput2d} active={[activeInputRow, activeInputCol, activeRow, activeCol]} kernelSize={kernelSize} dilation={dilation} padding={padding} className={`padded-grid padding-${padding} ${padding > 0 ? 'padding-active' : ''}`} /></div>
            <div className="kernel-editor"><span className="mini-label">KERNEL w · CLIQUEZ POUR MODIFIER</span><div className="kernel-edit-grid" style={gridStyle(kernelSize)}>{resizedKernel.flatMap((row, y) => row.map((value, x) => <button type="button" className="kernel-value" key={`${y}-${x}`} aria-label={`Kernel ligne ${y + 1}, colonne ${x + 1}: ${value}; cliquer pour changer`} onClick={() => updateKernelValue(y, x, value === 1 ? -1 : value + 1)}>{formatNumber(value)}</button>))}</div><span className="hint">Cliquez une valeur pour la modifier.</span></div>
            <FeatureMap values={result2d} position={safePosition2d} completed label="FEATURE MAP · SORTIE" />
          </div>
          <div className="position-control"><div className="position-heading"><span>POSITION {safePosition2d + 1} / {result2d.length * outCols}</span><span>SORTIE {result2d.length}×{outCols}</span></div><RangeControl label="" value={safePosition2d} min={0} max={Math.max(0, result2d.length * outCols - 1)} onChange={setPosition2d} hideValue /></div>
          <div className="calculation-detail"><span className="mini-label">CALCUL À LA POSITION ({activeRow + 1}, {activeCol + 1})</span><Calculation terms={terms2d} result={result2d[activeRow]?.[activeCol] ?? 0} /></div>
          <p className="takeaway">À retenir : chaque pixel de sortie résume le produit terme à terme entre un patch de l’image et le kernel partagé.</p>
        </section>
      )}

      {page === 'pooling' && (
        <section className="panel lesson-panel lesson-panel-pooling">
          <div className="pool-controls">
            <div className="segmented-control" aria-label="Opération de pooling">
              <button type="button" className={poolMode === 'max' ? 'segment-active' : ''} onClick={() => setPoolMode('max')}>Max pooling</button>
              <button type="button" className={poolMode === 'average' ? 'segment-active' : ''} onClick={() => setPoolMode('average')}>Average pooling</button>
            </div>
            <div className="size-picker"><span className="mini-label">FENÊTRE</span>{[2, 3, 4].map((size) => <button type="button" className={`choice-button ${poolSize === size ? 'active-choice' : ''}`} onClick={() => { setPoolSize(size); setPosition2d(0) }} key={size}>{size}×{size}</button>)}</div>
            <RangeControl label="Stride" value={poolStride} min={1} max={4} onChange={(value) => { setPoolStride(value); setPosition2d(0) }} />
          </div>
          <div className="position-control pool-position-control"><div className="position-heading"><span>POSITION {safePoolPosition + 1} / {poolPositions}</span><span>SORTIE {pooling.length}×{pooling[0]?.length ?? 0}</span></div><RangeControl label="" value={safePoolPosition} min={0} max={Math.max(0, poolPositions - 1)} onChange={setPosition2d} hideValue /></div>
          <div className="visual-row matrix-visual-row pool-visual-row">
            <div className="matrix-block"><div className="block-heading"><span className="mini-label">IMAGE D’ENTRÉE · 7×7</span><span className="legend"><i /> FENÊTRE</span></div><MatrixGrid values={input2d} active={[Math.floor(safePoolPosition / Math.max(1, pooling[0]?.length ?? 1)) * poolStride, (safePoolPosition % Math.max(1, pooling[0]?.length ?? 1)) * poolStride, poolSize, poolSize]} kernelSize={poolSize} /></div>
            <div className="pool-equation"><span className="pool-symbol">{poolMode === 'max' ? 'max' : 'avg'}</span><span>({poolSize * poolSize <= 4 ? Array.from({ length: poolSize * poolSize }, (_, index) => `x${index + 1}`).join(', ') : `x1, …, x${poolSize * poolSize}`})</span><b>→</b><strong>{formatNumber(pooling[Math.floor(safePoolPosition / (pooling[0]?.length ?? 1))]?.[safePoolPosition % (pooling[0]?.length ?? 1)] ?? 0)}</strong></div>
            <div className="pool-feature-map" style={{ '--pool-columns': pooling[0]?.length ?? 0 } as React.CSSProperties}>
              <FeatureMap values={pooling} position={safePoolPosition} completed label="SORTIE POOLING" />
            </div>
          </div>
        </section>
      )}

      {page === 'transpose' && (
        <section className="panel lesson-panel lesson-panel-transpose">
          <div className="size-picker"><span className="mini-label">KERNEL PARTAGÉ AVEC CONVOLUTION 2D</span>{[3, 4, 5, 6].map((size) => <button type="button" className={`choice-button ${kernelSize === size ? 'active-choice' : ''}`} onClick={() => changeKernelSize(size)} key={size}>{size}×{size}</button>)}</div>
          <div className="position-control"><div className="position-heading"><span>ÉTAPE {transposeStep + 1} / {transposeSteps}</span><span>SORTIE {transposedResult.length}×{transposeCols} = (7−1)+{kernelSize}</span></div><button type="button" className="choice-button play-button" onClick={() => { if (!playing && transposeStep >= transposeSteps - 1) setPosition2d(0); setPlaying(!playing) }}>{playing ? 'Pause' : 'Lecture'}</button><RangeControl label="Avancement" value={transposeStep} min={0} max={transposeSteps - 1} hideValue onChange={(value) => { setPlaying(false); setPosition2d(value) }} /></div>
          <div className="visual-row matrix-visual-row transpose-output" style={{ '--transpose-cell': `${Math.min(30, Math.floor(315 / transposedResult.length))}px` } as CSSProperties}>
            <div className="matrix-block transpose-input"><div className="block-heading"><span className="mini-label">IMAGE D’ENTRÉE · 7×7</span></div><MatrixGrid values={input2d} active={isFinal ? null : [sourceRow, sourceCol, sourceRow, sourceCol]} kernelSize={1} /></div>
            <div className="kernel-editor"><span className="mini-label">KERNEL w</span><div className="kernel-edit-grid" style={gridStyle(kernelSize)}>{resizedKernel.flatMap((row, y) => row.map((value, x) => <button type="button" className="kernel-value" key={`${y}-${x}`} onClick={() => updateKernelValue(y, x, value === 1 ? -1 : value + 1)}>{formatNumber(value)}</button>))}</div><span className="hint">Les poids sont partagés avec la page convolution 2D.</span></div>
            <div className="feature-wrap">
              <p className="mini-label">{isFinal ? 'SORTIE COMPLÈTE' : 'SORTIE EN CONSTRUCTION'}</p>
              <div className="matrix-grid feature-grid" style={gridStyle(transposeCols)}>
                {accumulated.flatMap((row, y) =>
                  row.map((value, x) => {
                    const inShadow = !isFinal && y >= sourceRow && y < sourceRow + kernelSize && x >= sourceCol && x < sourceCol + kernelSize
                    const filled = touched[y][x]
                    return (
                      <div className={`matrix-cell feature-cell ${filled ? 'filled-cell' : ''} ${inShadow ? 'shadow-cell' : ''}`} key={`${y}-${x}`} title={`Cumul : ${formatNumber(value)}`}>
                        {inShadow ? formatNumber(sourceValue * resizedKernel[y - sourceRow][x - sourceCol]) : filled ? formatNumber(value) : '·'}
                      </div>
                    )
                  }),
                )}
              </div>
            </div>
          </div>
          <div className="transpose-result"><span className="transpose-result-label">{isFinal ? `Résultat final : les ${transposeInputSteps} pixels ont été traités. La sortie équivaut à une corrélation avec le kernel retourné.` : `Pixel (${sourceRow + 1}, ${sourceCol + 1}) = ${sourceValue} : ajout de ${sourceValue} × kernel sur la zone ombrée (lignes ${sourceRow + 1}–${sourceRow + kernelSize}, colonnes ${sourceCol + 1}–${sourceCol + kernelSize}).`}</span></div>
        </section>
      )}

        <footer>TP10 · COMPRENDRE LES OPÉRATIONS SPATIALES DES CNN</footer>
      </div>
    </main>
  )
}

function InfoCard({ title, body, detail }: { title: string; body: string; detail: string }) {
  return <div className="info-card"><h3>{title}</h3><strong>{body}</strong><p>{detail}</p></div>
}

export default App
