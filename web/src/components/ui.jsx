import { LEVELS, pct } from '../api'

export function Card({ title, right, children, className = '' }) {
  return (
    <section className={`card p-5 ${className}`}>
      {(title || right) && (
        <div className="mb-3 flex items-center justify-between gap-3">
          {title && <h3 className="label">{title}</h3>}
          {right}
        </div>
      )}
      {children}
    </section>
  )
}

export function LevelPill({ level, big = false }) {
  const L = LEVELS[level] || LEVELS.LOW
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full font-bold tracking-wide ${big ? 'px-4 py-1.5 text-base' : 'px-2.5 py-0.5 text-xs'}`}
      style={{ background: `${L.color}22`, color: L.color, border: `1px solid ${L.color}66` }}
    >
      <span className="h-2 w-2 rounded-full" style={{ background: L.color }} />
      {L.text.toUpperCase()}
    </span>
  )
}

/** Ring gauge for a probability. */
export function Gauge({ p, level, size = 220 }) {
  const L = LEVELS[level] || LEVELS.LOW
  const r = size / 2 - 16
  const c = 2 * Math.PI * r
  const arc = 0.75 // 270 degree gauge
  const v = Math.max(0, Math.min(1, p ?? 0))
  const ticks = [0.1, 0.3, 0.6]
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`Probability ${pct(p)}`}>
      <g transform={`rotate(135 ${size / 2} ${size / 2})`}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#1b2a50" strokeWidth="14"
          strokeDasharray={`${c * arc} ${c}`} strokeLinecap="round" />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={L.color} strokeWidth="14"
          strokeDasharray={`${c * arc * Math.max(v, 0.012)} ${c}`} strokeLinecap="round"
          style={{ transition: 'stroke-dasharray .8s ease, stroke .4s' }} />
        {ticks.map((t) => {
          const a = (t * arc * 2 * Math.PI)
          const x1 = size / 2 + (r - 11) * Math.cos(a), y1 = size / 2 + (r - 11) * Math.sin(a)
          const x2 = size / 2 + (r + 11) * Math.cos(a), y2 = size / 2 + (r + 11) * Math.sin(a)
          return <line key={t} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#060b1a" strokeWidth="3" />
        })}
      </g>
      <text x="50%" y="47%" textAnchor="middle" fill="#e8eeff" fontSize={size * 0.22} fontWeight="800" className="tabular">
        {p == null ? '–' : `${Math.round(v * 100)}%`}
      </text>
      <text x="50%" y="61%" textAnchor="middle" fill={L.color} fontSize={size * 0.065} fontWeight="700" letterSpacing="2">
        {L.text.toUpperCase()} RISK
      </text>
    </svg>
  )
}

export function Stat({ label, value, sub, color }) {
  return (
    <div className="card px-4 py-3">
      <div className="label">{label}</div>
      <div className="mt-1 text-2xl font-extrabold tabular" style={{ color: color || '#e8eeff' }}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-muted">{sub}</div>}
    </div>
  )
}

export function Loading({ what = 'data', error }) {
  return (
    <div className="card p-6 text-sm text-muted">
      {error ? <span className="text-severe">Could not load {what}: {error}</span> : <>Loading {what}…</>}
    </div>
  )
}
