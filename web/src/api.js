import { useEffect, useState, useCallback } from 'react'

export async function getJSON(path) {
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}

/** Fetch `path`, optionally re-fetching every `refreshMs`. */
export function useApi(path, refreshMs = 0) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const load = useCallback(() => {
    if (!path) return
    getJSON(path).then((d) => { setData(d); setError(null) }).catch((e) => setError(e.message))
  }, [path])
  useEffect(() => {
    load()
    if (!refreshMs) return
    const id = setInterval(load, refreshMs)
    return () => clearInterval(id)
  }, [load, refreshMs])
  return { data, error, reload: load }
}

export const LEVELS = {
  LOW: { color: '#3ddc97', text: 'Low', note: 'Quiet conditions. Strong flares unlikely.' },
  MODERATE: { color: '#f5c451', text: 'Moderate', note: 'An M-class flare is possible. Monitor HF radio and GNSS.' },
  HIGH: { color: '#ff8a3d', text: 'High', note: 'M-class flare likely. Expect possible HF radio blackouts on the dayside.' },
  SEVERE: { color: '#ff4d6d', text: 'Severe', note: 'Major flaring expected. Prepare for R2+ radio blackouts.' },
}

export function levelOf(p) {
  if (p < 0.1) return 'LOW'
  if (p < 0.3) return 'MODERATE'
  if (p < 0.6) return 'HIGH'
  return 'SEVERE'
}

export function fluxClass(f) {
  if (!f || f <= 0) return '–'
  const tbl = [['X', 1e-4], ['M', 1e-5], ['C', 1e-6], ['B', 1e-7], ['A', 1e-8]]
  for (const [l, b] of tbl) if (f >= b) return `${l}${(f / b).toFixed(1)}`
  return `A${(f / 1e-8).toFixed(1)}`
}

export const pct = (p, d = 0) => (p == null ? '–' : `${(p * 100).toFixed(d)}%`)
export const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? '–' : Number(v).toFixed(d))

export function utc(iso, withDate = true) {
  if (!iso) return '–'
  const d = new Date(iso)
  const t = d.toISOString()
  return withDate ? `${t.slice(0, 10)} ${t.slice(11, 16)} UTC` : `${t.slice(11, 16)} UTC`
}
