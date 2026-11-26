import { useEffect, useState } from 'react'
import Live from './pages/Live'
import Skill from './pages/Skill'
import Compare from './pages/Compare'
import Replay from './pages/Replay'
import Method from './pages/Method'
import { useApi } from './api'

const TABS = [
  ['live', 'Live', Live],
  ['skill', 'Skill scorecard', Skill],
  ['noaa', 'vs NOAA', Compare],
  ['replay', 'Storm replay', Replay],
  ['method', 'How it works', Method],
]

function Clock() {
  const [t, setT] = useState(() => new Date())
  useEffect(() => { const id = setInterval(() => setT(new Date()), 1000); return () => clearInterval(id) }, [])
  return <span className="tabular">{t.toISOString().slice(11, 19)} UTC</span>
}

function Logo() {
  return (
    <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
      <defs>
        <radialGradient id="lg" cx="40%" cy="40%"><stop offset="0%" stopColor="#ffd27a" /><stop offset="100%" stopColor="#ff6a1a" /></radialGradient>
      </defs>
      {[...Array(12)].map((_, k) => (
        <line key={k} x1="17" y1="2" x2="17" y2="6" stroke="#ff8a3d" strokeWidth="2" strokeLinecap="round" transform={`rotate(${k * 30} 17 17)`} />
      ))}
      <circle cx="17" cy="17" r="8.5" fill="url(#lg)" />
      <path d="M11 18.5 L15 18.5 L17 13 L19 22 L21 17 L24 17" fill="none" stroke="#060b1a" strokeWidth="1.6" strokeLinejoin="round" />
    </svg>
  )
}

export default function App() {
  const [tab, setTab] = useState(() => (location.hash.slice(1) || 'live'))
  const health = useApi('/api/health', 30_000)
  useEffect(() => { location.hash = tab }, [tab])
  const Page = (TABS.find((t) => t[0] === tab) || TABS[0])[2]
  const ok = health.data?.ok && !health.data?.stale

  return (
    <div className="mx-auto max-w-[1400px] px-4 pb-12 sm:px-6">
      <header className="flex flex-wrap items-center justify-between gap-4 py-5">
        <div className="flex items-center gap-3">
          <Logo />
          <div>
            <h1 className="text-xl font-extrabold tracking-tight">Helio<span className="text-sun">Sentry</span></h1>
            <p className="text-xs text-muted">Calibrated 24-hour solar flare forecasts from 30 years of NOAA GOES data</p>
          </div>
        </div>
        <div className="flex items-center gap-4 text-xs text-muted">
          <span className="flex items-center gap-1.5">
            <span className={`live-dot h-2 w-2 rounded-full ${ok ? 'bg-low' : 'bg-moderate'}`} />
            {ok ? 'LIVE · NOAA SWPC' : health.data?.stale ? 'CACHED DATA' : 'CONNECTING'}
          </span>
          <Clock />
        </div>
      </header>

      <nav className="mb-5 flex gap-1 overflow-x-auto rounded-2xl border border-line bg-panel/70 p-1" aria-label="Sections">
        {TABS.map(([k, label]) => (
          <button key={k} onClick={() => setTab(k)}
            className={`whitespace-nowrap rounded-xl px-4 py-2 text-sm font-semibold transition ${tab === k ? 'bg-sun text-space' : 'text-muted hover:bg-line/60 hover:text-ink'}`}>
            {label}
          </button>
        ))}
      </nav>

      <main><Page /></main>

      <footer className="mt-10 text-center text-xs text-muted">
        HelioSentry · StarForge SW-2 · Data: NOAA SWPC &amp; NCEI (public domain) · Forecasts are experimental, not an official warning.
      </footer>
    </div>
  )
}
