import { pct } from '../api'

/** "Why?" panel: SHAP drivers as signed bars with plain-English text. */
export function Drivers({ drivers = [] }) {
  const max = Math.max(...drivers.map((d) => Math.abs(d.impact)), 0.01)
  return (
    <ul className="space-y-3">
      {drivers.map((d) => {
        const up = d.impact > 0
        const w = `${(Math.abs(d.impact) / max) * 100}%`
        return (
          <li key={d.feature}>
            <div className="flex items-start justify-between gap-3">
              <p className="text-sm leading-snug text-ink">{d.text}</p>
              <span className={`shrink-0 rounded-md px-1.5 py-0.5 text-[11px] font-bold ${up ? 'bg-severe/15 text-severe' : 'bg-low/15 text-low'}`}>
                {up ? '▲ raises risk' : '▼ lowers risk'}
              </span>
            </div>
            <div className="mt-1.5 h-1.5 w-full rounded-full bg-line/60">
              <div className="h-1.5 rounded-full" style={{ width: w, background: up ? '#ff4d6d' : '#3ddc97' }} />
            </div>
            <div className="mt-0.5 text-[11px] text-muted">{d.label}</div>
          </li>
        )
      })}
    </ul>
  )
}

/** Solar disk with sunspot regions placed by heliographic latitude / longitude. */
export function SunDisk({ regions = [], size = 260 }) {
  const R = size / 2 - 10
  const cx = size / 2, cy = size / 2
  const pos = (lat, lon) => {
    const la = (lat * Math.PI) / 180, lo = (lon * Math.PI) / 180
    return [cx + R * Math.cos(la) * Math.sin(lo), cy - R * Math.sin(la)]
  }
  const color = (p) => (p >= 0.3 ? '#ff4d6d' : p >= 0.1 ? '#ff8a3d' : p >= 0.03 ? '#f5c451' : '#9fb0dd')
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Sunspot regions on the solar disk">
      <defs>
        <radialGradient id="sun" cx="45%" cy="42%" r="65%">
          <stop offset="0%" stopColor="#ffcf7a" />
          <stop offset="55%" stopColor="#ff9a3d" />
          <stop offset="100%" stopColor="#c2410c" />
        </radialGradient>
        <radialGradient id="glow" r="50%">
          <stop offset="80%" stopColor="#ff8a3d" stopOpacity="0.35" />
          <stop offset="100%" stopColor="#ff8a3d" stopOpacity="0" />
        </radialGradient>
      </defs>
      <circle cx={cx} cy={cy} r={R + 10} fill="url(#glow)" />
      <circle cx={cx} cy={cy} r={R} fill="url(#sun)" />
      {[-60, -30, 0, 30, 60].map((l) => (
        <ellipse key={l} cx={cx} cy={cy - R * Math.sin((l * Math.PI) / 180)} rx={R * Math.cos((l * Math.PI) / 180)} ry={2}
          fill="none" stroke="#7c2d12" strokeOpacity="0.25" />
      ))}
      <line x1={cx} y1={cy - R} x2={cx} y2={cy + R} stroke="#7c2d12" strokeOpacity="0.25" />
      {regions.filter((r) => Math.abs(r.lon) <= 95).map((r) => {
        const [x, y] = pos(r.lat, Math.max(-90, Math.min(90, r.lon)))
        const rad = 4 + Math.sqrt(r.area) / 3.2
        return (
          <g key={r.region}>
            <circle cx={x} cy={y} r={rad} fill="#1a0f0a" stroke={color(r.p_m_mcintosh)} strokeWidth="2.5" />
            <text x={x} y={y - rad - 4} textAnchor="middle" fontSize="11" fontWeight="700" fill="#fff"
              stroke="#060b1a" strokeWidth="3" paintOrder="stroke">{r.region}</text>
          </g>
        )
      })}
      <text x={6} y={size - 6} fontSize="10" fill="#8b9bc6">E</text>
      <text x={size - 14} y={size - 6} fontSize="10" fill="#8b9bc6">W</text>
    </svg>
  )
}

export function Watchlist({ regions = [] }) {
  if (!regions.length) return <p className="text-sm text-muted">No numbered sunspot regions on the disk today.</p>
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm tabular">
        <thead>
          <tr className="text-left text-[11px] uppercase tracking-wider text-muted">
            <th className="py-1.5 pr-3">Region</th><th className="pr-3">Location</th><th className="pr-3">McIntosh</th>
            <th className="pr-3">Magnetic</th><th className="pr-3 text-right">Area</th>
            <th className="pr-3 text-right" title="Historical M-flare rate for this McIntosh + magnetic class (1996-2021)">Class rate</th>
            <th className="text-right">NOAA</th>
          </tr>
        </thead>
        <tbody>
          {regions.map((r) => (
            <tr key={r.region} className="border-t border-line/70">
              <td className="py-1.5 pr-3 font-bold">AR {r.region}</td>
              <td className="pr-3">{r.location}</td>
              <td className="pr-3 font-mono">{r.mcintosh}</td>
              <td className="pr-3 text-xs">{r.mag.toLowerCase().replace(/-/g, '‑')}</td>
              <td className="pr-3 text-right">{r.area}</td>
              <td className="pr-3 text-right font-semibold" style={{ color: r.p_m_mcintosh >= 0.1 ? '#ff8a3d' : '#e8eeff' }}>{pct(r.p_m_mcintosh)}</td>
              <td className="text-right text-muted">{r.noaa_m_prob == null ? '–' : pct(r.noaa_m_prob)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
